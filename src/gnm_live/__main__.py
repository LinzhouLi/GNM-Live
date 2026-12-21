"""Allow python -m gnm_live to provide the same commands as gnm-live."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
