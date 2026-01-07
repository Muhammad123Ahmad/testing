"""

we have made vol_start and vol_end optional can be none in both surahinfo and general tafsir section 

"""

from uuid import uuid4
from langchain_core.documents import Document
from pydantic import BaseModel, Field


class SurahInfo(BaseModel):
    """Information about a Surah covered in the Tafsir."""
    
    surah_number: int = Field(..., description="The number of the Surah (1-114).")
    heading: str = Field(..., description="The Arabic name/heading of the Surah.")
    page_start: int = Field(..., description="Starting page number in the book.")
    vol_start: int | None = Field(None, description="Starting volume number (may be None).")
    page_end: int = Field(..., description="Ending page number in the book.")
    vol_end: int | None = Field(None, description="Ending volume number (may be None).")


class GeneralTafsirSection(BaseModel):
    """General introductory or supplementary Tafsir sections."""
    
    general_tafsir_id: int = Field(..., description="Unique identifier for the section.")
    heading: str = Field(..., description="Title/heading of the section.")
    page_start: int = Field(..., description="Starting page number.")
    vol_start: int | None = Field(None, description="Starting volume number (may be None).")
    page_end: int = Field(..., description="Ending page number.")
    vol_end: int | None = Field(None, description="Ending volume number (may be None).")


class TafsirEntry(BaseModel):
    """Individual Tafsir commentary entry."""
    
    general_tafsir_id: int | None = Field(
        None, 
        description="ID if this is a general section (not Surah-specific)."
    )
    surah_number: int | None = Field(
        None, 
        description="Surah number if this is Surah-specific commentary."
    )
    page_number: int = Field(..., description="Page number in the book.")
    volume: str = Field(..., description="Volume number as string.")
    text: str = Field(..., description="The actual Tafsir commentary text in Arabic.")


class TafsirBook(BaseModel):
    """Complete Tafsir book metadata and structure."""
    
    book_id: int = Field(..., description="Unique identifier for the Tafsir book.")
    book_name: str = Field(..., description="Name of the Tafsir book in Arabic.")
    author_id: int = Field(..., description="Unique identifier for the author.")
    author_name: str = Field(..., description="Full name of the author in Arabic.")
    death_hijri: int | None = Field(
        None, 
        description="Year of author's death in Hijri calendar."
    )
    volumes: int = Field(..., description="Total number of volumes.")
    edition: str = Field(..., description="Edition information in Arabic.")
    publisher: str = Field(..., description="Publisher name and location.")
    publication_date: str | None = Field(
        None, 
        description="Publication date (may be null)."
    )
    surahs: list[SurahInfo] = Field(
        ..., 
        description="List of Surahs covered in this Tafsir."
    )
    general_tafsir: list[GeneralTafsirSection] = Field(
        ..., 
        description="List of general/introductory sections."
    )
    tafsir: list[TafsirEntry] = Field(
        ..., 
        description="List of all Tafsir commentary entries."
    )


class TafsirChunk(BaseModel):
    """Chunk representation for vector store ingestion.
    
    Each Tafsir entry may be split into multiple chunks if text is long.
    """
    
    chunk_id: str
    
    # Text content
    text: str
    
    # Source information
    book_id: int
    book_name: str
    author_name: str
    
    # Surah/section information
    surah_number: int | None
    surah_name: str | None
    general_tafsir_id: int | None
    general_tafsir_heading: str | None
    
    # Location information
    page_number: int
    volume: str
    entry_index: int  # Index in the original tafsir list
    
    # Statistics
    text_length: int
    is_general_tafsir: bool


class TafsirChunks(BaseModel):
    chunks: list[TafsirChunk]
    
    def to_qdrant_docs(self) -> tuple[list[Document], list[str]]:
        """Convert chunks to Qdrant documents with rich metadata.
        
        Page content uses Arabic text for semantic search.
        """
        qdrant_docs = []
        doc_ids = []
        
        for chunk in self.chunks:
            # Use Arabic text for semantic search
            page_content = chunk.text
            
            metadata_dict = {
                # Book information
                "book_id": chunk.book_id,
                "book_name": chunk.book_name,
                "author_name": chunk.author_name,
                
                # Surah/section information
                "surah_number": chunk.surah_number,
                "surah_name": chunk.surah_name,
                "general_tafsir_id": chunk.general_tafsir_id,
                "general_tafsir_heading": chunk.general_tafsir_heading,
                "is_general_tafsir": chunk.is_general_tafsir,
                
                # Location information
                "page_number": chunk.page_number,
                "volume": chunk.volume,
                "entry_index": chunk.entry_index,
                
                # Text information
                "text_length": chunk.text_length,
                "text": chunk.text,
            }
            
            doc = Document(
                page_content=page_content,
                metadata=metadata_dict,
            )
            qdrant_docs.append(doc)
            doc_ids.append(str(uuid4()))
            
        return qdrant_docs, doc_ids