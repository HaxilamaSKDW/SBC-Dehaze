import sys
from test import main

if __name__ == "__main__":
    if "--unpaired" not in sys.argv:
        sys.argv.append("--unpaired")
    main()
