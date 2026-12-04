"""Bound multipart request bodies without buffering entire uploads in RAM."""
from starlette.responses import JSONResponse

from asset_inventory.server.api.errors import ApiError


class RequestSizeLimit:
    def __init__(self, app, max_bytes):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        try:
            declared = int(headers.get(b"content-length", b"0"))
            if declared < 0:
                raise ValueError()
        except ValueError:
            await JSONResponse({"error": {"code": "invalid_length", "message": "Invalid content length"}}, status_code=400)(scope, receive, send)
            return
        if declared > self.max_bytes:
            await JSONResponse({"error": {"code": "request_too_large", "message": "Request exceeds the upload limit"}}, status_code=413)(scope, receive, send)
            return
        consumed = 0
        async def limited_receive():
            nonlocal consumed
            message = await receive()
            if message["type"] == "http.request":
                consumed += len(message.get("body", b""))
                if consumed > self.max_bytes:
                    raise ApiError(413, "request_too_large", "Request exceeds the upload limit")
            return message
        await self.app(scope, limited_receive, send)
