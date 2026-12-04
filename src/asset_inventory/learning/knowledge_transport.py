"""Bound public requests and retain only resumable partial downloads."""

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import re
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MIB = 1024**2
USER_AGENT = "AssetStudio/1.0 (bounded educational dataset acquisition; project documentation: https://www.mediawiki.org/wiki/API:Etiquette)"


def public_https(url: str, hosts: frozenset[str]) -> bool:
    """Accept only ordinary HTTPS requests to connector-owned hostnames."""
    try:
        address = urlsplit(url)
        return (address.scheme == "https" and address.hostname in hosts and address.port in (None, 443)
                and not address.username and not address.password and not address.fragment
                and not any(ord(char) < 33 for char in url))
    except (TypeError, ValueError):
        return False


class TransportError(ValueError):
    def __init__(self, reason: str, retry_at: str | None = None):
        super().__init__(reason)
        self.retry_at = retry_at


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise TransportError("unexpected_redirect")


class PublicTransport:
    """Only issue read requests. Hard bounds apply even when Content-Length is absent."""

    def __init__(self, reserve, *, opener=None, user_agent: str=USER_AGENT):
        self.reserve = reserve
        self.opener = opener or build_opener(NoRedirect())
        self.user_agent = user_agent

    def _open(self, url: str, hosts: frozenset[str], extra: dict | None = None):
        if not public_https(url, hosts):
            raise TransportError("unapproved_host")
        request = Request(url, headers={"User-Agent":self.user_agent,"Accept-Encoding":"identity",**(extra or {})})
        try:
            return self.opener.open(request, timeout=10)
        except HTTPError as error:
            try:
                stamp = error.headers.get("Retry-After", "")
                when = None
                if stamp.isdigit():
                    when = datetime.now(timezone.utc) + timedelta(seconds=min(int(stamp), 86400))
                elif stamp:
                    try:
                        when = parsedate_to_datetime(stamp).astimezone(timezone.utc)
                    except (ValueError, TypeError):
                        pass
                raise TransportError("rate_limited" if error.code in (429,503) else f"http_{error.code}",
                                     when.isoformat() if when else None) from error
            finally:
                error.close()
        except OSError as error:
            raise TransportError("network_unavailable") from error

    def json(self, url: str, hosts: frozenset[str], params: dict, limit: int=MIB):
        return json.loads(self.bytes(url+"?"+urlencode(params), hosts, limit))

    def bytes(self, url: str, hosts: frozenset[str], limit: int) -> bytes:
        self.reserve(limit+1)
        with self._open(url,hosts) as response:
            return b"".join(self._chunks(response,limit))

    @staticmethod
    def _chunks(response, limit: int):
        stamp=monotonic()
        total=0
        length=response.headers.get("Content-Length")
        if length and int(length)>limit:
            raise TransportError("response_too_large")
        while chunk:=response.read(min(64*1024,limit+1-total)):
            total+=len(chunk)
            if total>limit or monotonic()-stamp>22:
                raise TransportError("transfer_limit")
            yield chunk
        if length and total!=int(length):
            raise TransportError("transfer_interrupted")

    def image(self, url: str, hosts: frozenset[str], partial: Path, limit: int) -> bytes:
        """Use If-Range with a strong ETag; reject inconsistent partial responses."""
        stamp=partial.with_suffix(".etag")
        validator=stamp.read_text(encoding="utf-8") if stamp.is_file() else ""
        offset=partial.stat().st_size if validator and partial.is_file() else 0
        headers={"Range":f"bytes={offset}-","If-Range":validator} if 0<offset<limit else {}
        self.reserve(limit+1)
        try:
            with self._open(url,hosts,headers) as response:
                mime=response.headers.get_content_type()
                if mime not in ("image/jpeg","image/png","image/webp","application/octet-stream"):
                    raise TransportError("unsupported_mime")
                etag=response.headers.get("ETag","")
                if response.status==206:
                    match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",response.headers.get("Content-Range",""))
                    if (not headers or etag!=validator or not match or int(match[1])!=offset
                            or int(match[2])+1!=int(match[3]) or int(match[3])>limit):
                        raise TransportError("invalid_resume")
                    total=int(match[3])
                elif response.status==200:
                    total=None
                    offset=0
                else:
                    raise TransportError("unexpected_response")
                if re.fullmatch(r'"[^"\r\n]{1,200}"',etag):
                    stamp.write_text(etag,encoding="utf-8")
                else:
                    stamp.unlink(missing_ok=True)
                with partial.open("ab" if offset else "wb") as stream:
                    for chunk in self._chunks(response,limit-offset):
                        stream.write(chunk)
                if total is not None and partial.stat().st_size!=total:
                    raise TransportError("transfer_interrupted")
        except TransportError as error:
            if str(error) not in ("network_unavailable","rate_limited","transfer_interrupted"):
                partial.unlink(missing_ok=True)
                stamp.unlink(missing_ok=True)
            raise
        content=partial.read_bytes()
        partial.unlink(missing_ok=True)
        stamp.unlink(missing_ok=True)
        return content
