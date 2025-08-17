"""Resume OCR and text extraction utilities."""

import io
import os
import tempfile
import subprocess
import json
import re
import logging
from typing import Optional, Tuple
from PIL import Image
import pdfplumber
import pytesseract

logger = logging.getLogger(__name__)


def _has_text_in_pdf(pdf_path: str, sample_pages: int = 2) -> bool:
    """Check if PDF contains extractable text (not scanned).
    
    Args:
        pdf_path: Path to PDF file
        sample_pages: Number of pages to sample for text detection
        
    Returns:
        True if PDF contains extractable text
    """
    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages = pdf.pages[:sample_pages]
            txt = " ".join(p.extract_text() or "" for p in pages)
            return len((txt or "").strip()) > 40
    except Exception as e:
        logger.warning(f"Error checking PDF text content: {e}")
        return False


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from PDF using digital extraction or OCR.
    
    Args:
        pdf_path: Path to PDF file
        
    Returns:
        Extracted text content
        
    Raises:
        Exception: If all extraction methods fail
    """
    logger.info(f"Extracting text from PDF: {pdf_path}")
    
    # Try digital text extraction first
    if _has_text_in_pdf(pdf_path):
        logger.info("PDF contains digital text, using pdfplumber extraction")
        try:
            with pdfplumber.open(pdf_path) as pdf:
                text = "\n".join(p.extract_text() or "" for p in pdf.pages)
                return clean_text(text)
        except Exception as e:
            logger.warning(f"Digital extraction failed: {e}")
    
    # PDF is scanned, try OCR methods
    logger.info("PDF appears to be scanned, attempting OCR")
    
    # Try ocrmypdf if available (best quality)
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as out_pdf:
            out_pdf_path = out_pdf.name
        
        logger.info("Attempting OCR with ocrmypdf")
        subprocess.run([
            "ocrmypdf", 
            "--skip-text",  # Skip pages that already have text
            "--fast-web-view", "1",  # Optimize for web viewing
            pdf_path, 
            out_pdf_path
        ], check=True, capture_output=True, text=True)
        
        # Extract text from OCR'd PDF
        with pdfplumber.open(out_pdf_path) as pdf:
            text = "\n".join(p.extract_text() or "" for p in pdf.pages)
        
        # Clean up temporary file
        os.unlink(out_pdf_path)
        
        logger.info("OCR with ocrmypdf successful")
        return clean_text(text)
        
    except FileNotFoundError:
        logger.warning("ocrmypdf not found, falling back to pytesseract")
    except subprocess.CalledProcessError as e:
        logger.warning(f"ocrmypdf failed: {e}")
    except Exception as e:
        logger.warning(f"ocrmypdf error: {e}")
    
    # Fallback: rasterize pages with pdfplumber & pytesseract
    logger.info("Using pytesseract fallback")
    try:
        text_chunks = []
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                logger.debug(f"Processing page {i+1}/{len(pdf.pages)} with pytesseract")
                
                # Convert page to image
                img = page.to_image(resolution=300).original
                pil_img = Image.fromarray(img)
                
                # Extract text with pytesseract
                page_text = pytesseract.image_to_string(pil_img, config='--psm 6')
                text_chunks.append(page_text)
        
        text = "\n".join(text_chunks)
        logger.info("pytesseract OCR successful")
        return clean_text(text)
        
    except Exception as e:
        logger.error(f"All PDF extraction methods failed: {e}")
        raise Exception(f"Failed to extract text from PDF: {e}")


def extract_text_from_image(image_path: str) -> str:
    """Extract text from image using OCR.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Extracted text content
        
    Raises:
        Exception: If OCR fails
    """
    logger.info(f"Extracting text from image: {image_path}")
    
    try:
        img = Image.open(image_path)
        
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Extract text with pytesseract
        text = pytesseract.image_to_string(img, config='--psm 6')
        
        logger.info("Image OCR successful")
        return clean_text(text)
        
    except Exception as e:
        logger.error(f"Image OCR failed: {e}")
        raise Exception(f"Failed to extract text from image: {e}")


def clean_text(text: str) -> str:
    """Clean and normalize extracted text.
    
    Args:
        text: Raw extracted text
        
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    
    # Collapse excessive whitespace
    text = re.sub(r"[ \t]+", " ", text)
    
    # Reduce excessive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    
    # Fix hyphen breaks at line endings
    text = text.replace("-\n", "")
    
    # Remove common OCR artifacts
    text = re.sub(r"[^\x00-\x7F]+", " ", text)  # Remove non-ASCII chars
    text = re.sub(r"\s+", " ", text)  # Normalize whitespace
    
    return text.strip()


def detect_file_type(file_path: str) -> str:
    """Detect file type based on extension.
    
    Args:
        file_path: Path to file
        
    Returns:
        File type: 'pdf', 'image', or 'text'
    """
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == '.pdf':
        return 'pdf'
    elif ext in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.gif']:
        return 'image'
    elif ext in ['.txt', '.md', '.rtf']:
        return 'text'
    else:
        return 'unknown'


def extract_resume_text(file_path: str) -> str:
    """Extract text from resume file (PDF, image, or text).
    
    Args:
        file_path: Path to resume file
        
    Returns:
        Extracted text content
        
    Raises:
        Exception: If extraction fails or file type unsupported
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Resume file not found: {file_path}")
    
    file_type = detect_file_type(file_path)
    
    logger.info(f"Processing resume file: {file_path} (type: {file_type})")
    
    if file_type == 'pdf':
        return extract_text_from_pdf(file_path)
    elif file_type == 'image':
        return extract_text_from_image(file_path)
    elif file_type == 'text':
        with open(file_path, 'r', encoding='utf-8') as f:
            return clean_text(f.read())
    else:
        raise ValueError(f"Unsupported file type: {file_type} for file: {file_path}")


def test_ocr_dependencies() -> dict:
    """Test if OCR dependencies are available.
    
    Returns:
        Dictionary with availability status of OCR tools
    """
    status = {
        'pytesseract': False,
        'ocrmypdf': False,
        'pdfplumber': False
    }
    
    # Test pytesseract
    try:
        pytesseract.get_tesseract_version()
        status['pytesseract'] = True
    except Exception:
        pass
    
    # Test ocrmypdf
    try:
        subprocess.run(['ocrmypdf', '--version'], 
                      capture_output=True, check=True)
        status['ocrmypdf'] = True
    except Exception:
        pass
    
    # Test pdfplumber
    try:
        import pdfplumber
        status['pdfplumber'] = True
    except Exception:
        pass
    
    return status