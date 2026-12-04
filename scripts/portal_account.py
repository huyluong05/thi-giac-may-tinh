"""Create an Asset Studio account from the local operator terminal."""
import argparse
from getpass import getpass

from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.app import app


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username",required=True)
    parser.add_argument("--name",required=True)
    parser.add_argument("--role",choices=("ADMIN","USER"),default="ADMIN")
    args=parser.parse_args()
    if len(args.name)>80:
        parser.error("Tên hiển thị tối đa 80 ký tự.")
    password=getpass("Mật khẩu (ít nhất 12 ký tự): ")
    if password!=getpass("Xác nhận mật khẩu: "):
        parser.error("Mật khẩu xác nhận chưa khớp.")
    try:
        account=app.state.portal_auth.create(args.username,args.name,password,args.role)
    except ApiError as error:
        parser.error(error.detail["message"])
    print(f"Đã tạo {account['username']} ({account['role']}).")


if __name__=="__main__":
    main()
