from collections.abc import Callable
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from task1 import FiqhChunk, FiqhChunks, FiqhDataset
from typing import Optional

class FiqhChunker:
    """Chunker for Fiqh content handling composite IDs and recursive hierarchy."""

    def __init__(
        self,
        fiqh_data: FiqhDataset,
        chunk_size: int = 1500,
        chunk_overlap: int = 300,
        length_function: Callable[[str], int] = len,
    ):
        self.fiqh_data = fiqh_data
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_function = length_function

        # 1. Maps for Standard Integer IDs (Cleaned by task1.py)
        self.books = {b.book_id: b for b in fiqh_data.books}
        self.kitabs = {k.id: k for k in fiqh_data.kitabs}
        self.babs = {b.id: b for b in fiqh_data.babs}
        
        # 2. SPECIAL MAP for Subsections
        # This map allows us to use the Integer '501' to find the 
        # Subsection object that has the string ID 'kitab_0005_sub_01'
        self.sub_map = {}
        for s in fiqh_data.subsections:
            # Join all digits: "kitab_0005_sub_01" -> "000501" -> int 501
            digits = "".join(filter(str.isdigit, s.sub_id))
            if digits:
                self.sub_map[int(digits)] = s

    def run(self) -> FiqhChunks:
        """Convert Fiqh content units into chunks with rich metadata."""
        chunked_units = []

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
            length_function=self.length_function,
        )

        for unit in tqdm(self.fiqh_data.content_units, desc="Chunking Fiqh content"):

            # --- 1. HIERARCHY LADDER (Climbing up to find titles) ---
            
            kitab = None
            bab = None
            sub = None

            # Path A: Directly under a Kitab
            if unit.parent_table == "kitabs":
                kitab = self.kitabs.get(unit.parent_id)

            # Path B: Under a Bab (Get Bab -> then Kitab)
            elif unit.parent_table == "babs":
                bab = self.babs.get(unit.parent_id)
                if bab:
                    kitab = self.kitabs.get(bab.kitab_id)

            # Path C: Under a Subsection (Get Sub -> Bab -> Kitab)
            elif unit.parent_table == "subsections":
                # Match integer parent_id (501) to our sub_map
                sub = self.sub_map.get(unit.parent_id)
                if sub:
                    bab = self.babs.get(sub.bab_id)
                    kitab = self.kitabs.get(sub.kitab_id)

            # --- 2. BOOK & AUTHOR LOOKUP ---
            # Try to find the book linked to the Kitab, otherwise fallback to book[0]
            book = self.books.get(kitab.book_id) if kitab else None
            if not book and self.fiqh_data.books:
                book = self.fiqh_data.books[0]

            # --- 3. SPLIT TEXT & ASSEMBLE ---
            chunks_texts = text_splitter.split_text(unit.text_content)

            for index, text_chunk in enumerate(chunks_texts):
                # Construct chunk_id: "subsections_501_1_0"
                chunk_id = f"{unit.parent_table}_{unit.parent_id}_{unit.id}_{index}"

                chunked_units.append(
                    FiqhChunk(
                        chunk_id=chunk_id,
                        unit_id=unit.id,
                        page_content=text_chunk,
                        
                        # IDs (Integers except sub_id)
                        book_id=getattr(book, "book_id", None),
                        kitab_id=getattr(kitab, "id", None),
                        bab_id=getattr(bab, "id", None),
                        sub_id=getattr(sub, "sub_id", None), # Keeps original string
                        
                        # Titles (Arabic) - These will NO LONGER be null
                        book_title_ar=getattr(book, "title_ar", None),
                        kitab_title_ar=getattr(kitab, "title_ar", None),
                        bab_title_ar=getattr(bab, "title_ar", None),
                        sub_title_ar=getattr(sub, "title_ar", None),
                        
                        # Scholarly Context
                        author=getattr(book, "author_name", None),
                        madhhab=getattr(book, "madhhab", None),
                        
                        # Location & Sequence
                        volume=unit.volume,
                        page=unit.page,
                        parent_table=unit.parent_table,
                        content_type=unit.content_type,
                        sequence_index=unit.sequence_index + index,
                    )
                )

        return FiqhChunks(chunks=chunked_units)