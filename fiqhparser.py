"""Parser for the Fiqh dataset."""

import json
from pathlib import Path
from loguru import logger

# Import the model we perfected earlier
from task1 import FiqhDataset

class FiqhParser:

    """
    Parser for the Fiqh dataset.
    Transforms raw JSON files into structured Python objects.
    """

    def __init__(self, dataset_path: Path | str, dev_mode: bool = False):
        self.dataset_path = (
            Path(dataset_path) if isinstance(dataset_path, str) else dataset_path
        )
        self.dev_mode = dev_mode

    def _parse_fiqh_json(self, json_file: Path) -> FiqhDataset:

        """Parse a single Fiqh JSON file into a FiqhDataset object."""

        logger.info(f"Processing: {json_file.name}")
        with open(json_file, encoding="utf-8") as f:
            data = json.load(f)
        return FiqhDataset.model_validate(data)

    def parse(self) -> list[FiqhDataset]:
        
        """Load all files and return a list of validated objects."""
        json_files = list(self.dataset_path.glob("*.json"))
        logger.info(f"Found {len(json_files)} files in {self.dataset_path}")

        if self.dev_mode:
            json_files = json_files[:10]  # Just 10 files for quick testing
            logger.info("Dev mode: ON (Processing limited to 10 files)")

        parsed_data = []
        for file_path in json_files:
            try:
                obj = self._parse_fiqh_json(file_path)
                parsed_data.append(obj)
            except Exception as e:
                logger.error(f"Failed to parse {file_path.name}: {e}")
                if not self.dev_mode:
                    raise 
        
        logger.success(f"Successfully created {len(parsed_data)} Fiqh objects!")
        return parsed_data