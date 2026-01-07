from fiqhparser import FiqhParser
from taskchunk import FiqhChunker 
from loguru import logger
import json
import statistics  # Standard library for math stats

def start_parsing():
    # 1. PATH CONFIGURATION
    DATA_PATH = "datafolder" 

    # 2. START PARSER
    parser = FiqhParser(dataset_path=DATA_PATH, dev_mode=False) 
    fiqh_objects = parser.parse()

    # 3. START CHUNKER
    logger.info("Starting the Chunking process...")
    
    all_chunks_list = [] # To store chunks from all books

    for entry in fiqh_objects:
        # Now 'entry' is a single FiqhDataset object which HAS .books
        chunker = FiqhChunker(fiqh_data=entry)
        final_chunks_container = chunker.run()
        
        # Add these chunks to our master list
        all_chunks_list.extend(final_chunks_container.chunks)

    # 4. PROOF OF GAIN
    print("\n" + "⭐" * 30)
    print("      PIPELINE COMPLETE")
    print("⭐" * 30)
    logger.success(f"Total Books Parsed: {len(fiqh_objects)}")
    logger.success(f"Total Chunks Created: {len(all_chunks_list)}")
    
    # 5. SHOWING THE WHOLE CHUNK OBJECT
    if final_chunks_container.chunks:
        sample = final_chunks_container.chunks[0] 
        print("\n" + "📦" * 20)
        print("   FULL CHUNK OBJECT SAMPLE")
        print("📦" * 20)
        full_chunk_dict = sample.model_dump()
        print(json.dumps(full_chunk_dict, indent=4, ensure_ascii=False))
        print("📦" * 20)


if __name__ == "__main__":
    start_parsing()