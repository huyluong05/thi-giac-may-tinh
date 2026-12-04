"""Export the frontend contract from the application itself."""
import json

from asset_inventory.config import PROJECT_ROOT
from asset_inventory.server.app import app


def main():
    destination = PROJECT_ROOT / "contracts/openapi.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(app.openapi(), indent=2, ensure_ascii=False), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
