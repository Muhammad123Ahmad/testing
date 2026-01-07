from uuid import uuid4
from pydantic import BaseModel, Field, field_validator, ConfigDict, AliasChoices
from langchain_core.documents import Document
from typing import List, Optional, Union, Any

class FiqhBaseModel(BaseModel):

    """Base model that handles common data cleaning for the Fiqh dataset."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    @field_validator('*', mode='before')
    @classmethod
 
    def handle_null_strings(cls, v: Any) -> Any:

        """Converts literal 'Null' strings into Python None objects."""

        if isinstance(v, str) and v.strip().lower() == "null":
            return None
        return v
    
    # ---------- ID Normalizer (Selective) ----------
    # We EXCLUDE "sub_id" from this list as per your instruction
    @field_validator("id", "book_id", "author_id", "kitab_id", "bab_id", "parent_id", mode="before", check_fields=False)
    @classmethod
    def extract_numeric_id(cls, v: Any) -> Any:
        if isinstance(v, str):
            v = v.strip()
            # Extracts only digits from simple IDs (e.g., 'kitab_07' -> 7)
            digits = "".join(filter(str.isdigit, v))
            if digits:
                return int(digits)
        return v

class FiqhBook(FiqhBaseModel):

    """Metadata for the primary Book/Source."""

    book_id: int = Field(..., description="Unique ID for the book")

    title_ar: str = Field(..., description="Arabic title of the book")

    title_en: Optional[str] = Field(None, description="English translation of the title")

    author_name: Optional[str] = Field(None, description="Name of the scholar/author")

    author_id: int = Field(..., description="ID of the author in the database")

    death_hijri: Optional[int] = Field(None, description="Author's death date in Hijri")

    madhhab: Optional[str] = Field(None, description="The legal school of thought (e.g., Hanafi, Shafi'i)")

    edition: Optional[str] = Field(None, description="Information about the book edition")

    source_publisher: Optional[str] = Field(None, alias="source/publisher", description="Publisher or digital source")

    publication_date: Optional[str] = Field(None, description="Date the book was published")

class FiqhKitab(FiqhBaseModel):

    """Major chapters (e.g., Kitab al-Salat)."""

    id: int = Field(..., description="Unique identifier for the Kitab")

    book_id: int = Field(..., description="Reference to the parent book")

    number: int = Field(..., description="Numerical order of the Kitab")

    title_ar: str = Field(..., description="Arabic title of the Kitab")

    title_en: Optional[str] = Field(None, description="English title of the Kitab")

    intro_ar: Optional[str] = Field(None, description="Arabic introductory text for the Kitab")

    has_babs: Optional[bool] = Field(None, description="Whether this Kitab contains sub-chapters (Babs)")

    bab_count: Optional[int] = Field(0, description="Number of Babs inside this Kitab")
    
    page_start: Optional[int] = Field(None, description="Starting page.")

    page_end: Optional[int] = Field(None, description="Ending page.")

class FiqhBab(FiqhBaseModel):

    """Sub-chapters within a Kitab (e.g., Bab al-Wudu)."""

    id: int = Field(..., description="Unique identifier for the Bab")

    kitab_id: int = Field(..., description="Reference to the parent Kitab")

    numbering: str = Field(..., description="Original numbering/label of the Bab")

    title_ar: str = Field(..., description="Arabic title of the Bab")

    title_en: Optional[str] = Field(None, description="English title of the Bab")

    intro_ar: Optional[str] = Field(None, description="Arabic introductory text for the Bab")

    has_subsections: bool = Field(..., description="Whether subsections exist.")

    subsection_count: int = Field(0, description="Number of subsections.")

    page_start: Optional[int] = Field(None, description="Starting page.")

    page_end: Optional[int] = Field(None, description="Ending page.")

class FiqhSubsection(FiqhBaseModel):

    """Detailed sections or headings within a Bab."""

    sub_id: str = Field(..., description="ID of the subsection")

    kitab_id: int = Field(..., description="Reference to the parent Kitab")

    bab_id: Optional[int] = Field(None, description="Reference to the parent Bab")

    sub_ordinal :int = Field(...,description = "sub ordinal")

    numbering: str = Field(..., description="Original numbering/label")

    title_ar: str = Field(..., description="Arabic title")

    title_en: Optional[str] = Field(None, description="English title")

    page_start: Optional[int] = Field(None, description="Starting page in the printed edition")

    page_end: Optional[int] = Field(None, description="Ending page in the printed edition")


class FiqhContentUnit(FiqhBaseModel):

    """The actual text units (paragraphs) for AI processing."""

    id: int = Field(..., description="Unique ID for the text unit")

    parent_table: str = Field(..., description="Specifies if parent is kitab, bab, or subsection")

    parent_id: int = Field(..., description="ID of the parent section")

    content_type: str = Field(..., description="Type (text, body, footnote, intro)")

    volume: Union[int, str] = Field(..., description="Volume number of the book")

    page: int = Field(..., description="Page number of the text")

    text_content: str = Field(..., description="The actual Fiqh text in Arabic")

    sequence_index: int = Field(..., description="Order of this unit within its section")


class FiqhDataset(FiqhBaseModel):

    """The master structure of a single Fiqh JSON file."""

    books: List[FiqhBook]

    kitabs: List[FiqhKitab] 

    babs: List[FiqhBab]

    subsections: List[FiqhSubsection]

    content_units: List[FiqhContentUnit] 


class FiqhChunk(BaseModel):
    """A granular Fiqh text chunk with rich metadata."""
    
    chunk_id: str

    # Original content unit reference
    unit_id: int

    # The actual text chunk
    page_content: str

    # Hierarchy IDs
    book_id: Optional[int] = None
    kitab_id: Optional[int] = None
    bab_id: Optional[int] = None
    sub_id: Optional[str] = None

    # Titles (for display purposes)
    book_title_ar: Optional[str] = None
    kitab_title_ar: Optional[str] = None
    bab_title_ar: Optional[str] = None
    sub_title_ar: Optional[str] = None

    # Scholarly context
    author: Optional[str] = None
    madhhab: Optional[str] = None

    # Location info
    volume: Union[int, str]
    page: int

    # Classification
    parent_table: str
    content_type: str
    sequence_index: int


class FiqhChunks(BaseModel):
    """Collection of FiqhChunks with Qdrant conversion."""

    chunks: List[FiqhChunk]

    def to_qdrant_docs(self) -> tuple[List[Document], List[str]]:
        """Convert chunks to Qdrant Documents with rich metadata."""
        qdrant_docs = []
        doc_ids = []

        for chunk in self.chunks:
            metadata_dict = {
                "unit_id": chunk.unit_id,
                "book_id": chunk.book_id,
                "kitab_id": chunk.kitab_id,
                "bab_id": chunk.bab_id,
                "sub_id": chunk.sub_id,
                "book_title_ar": chunk.book_title_ar,
                "kitab_title_ar": chunk.kitab_title_ar,
                "bab_title_ar": chunk.bab_title_ar,
                "sub_title_ar": chunk.sub_title_ar,
                "author": chunk.author,
                "madhhab": chunk.madhhab,
                "volume": chunk.volume,
                "page": chunk.page,
                "parent_table": chunk.parent_table,
                "content_type": chunk.content_type,
                "sequence_index": chunk.sequence_index,
                "chunk_id": chunk.chunk_id,
            }

            doc = Document(
                page_content=chunk.page_content,
                metadata=metadata_dict,
            )
            qdrant_docs.append(doc)
            doc_ids.append(str(uuid4()))

        return qdrant_docs, doc_ids
