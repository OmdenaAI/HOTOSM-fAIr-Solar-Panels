"""Entry point: python -m solar_panels [prepare|inspect]

prepare   Build chips, YOLO labels (detection + segmentation), semantic masks,
          source polygons, QA overlays and a report.
inspect   Report available image/annotation pairs without processing.
"""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
