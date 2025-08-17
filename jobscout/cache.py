"""Cache management for resume processing."""

import json
import os
import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

logger = logging.getLogger(__name__)

# Cache directory structure
CACHE_DIR = Path(".cache")
RESUME_CACHE_DIR = CACHE_DIR / "resumes"


def _ensure_cache_dirs():
    """Ensure cache directories exist."""
    CACHE_DIR.mkdir(exist_ok=True)
    RESUME_CACHE_DIR.mkdir(exist_ok=True)


def _get_file_hash(file_path: str) -> str:
    """Generate hash of file for cache key."""
    hasher = hashlib.sha256()
    
    # Include file path and modification time
    hasher.update(str(file_path).encode())
    
    if os.path.exists(file_path):
        # Include modification time and file size
        stat = os.stat(file_path)
        hasher.update(str(stat.st_mtime).encode())
        hasher.update(str(stat.st_size).encode())
    
    return hasher.hexdigest()[:16]  # Use first 16 chars


def _get_cache_paths(resume_path: str) -> Tuple[Path, Path]:
    """Get cache file paths for a resume.
    
    Returns:
        Tuple of (json_path, bullets_path)
    """
    file_hash = _get_file_hash(resume_path)
    filename = Path(resume_path).stem
    
    json_path = RESUME_CACHE_DIR / f"{filename}_{file_hash}.json"
    bullets_path = RESUME_CACHE_DIR / f"{filename}_{file_hash}_bullets.txt"
    
    return json_path, bullets_path


def is_cache_valid(resume_path: str) -> bool:
    """Check if cache exists and is valid for given resume.
    
    Args:
        resume_path: Path to resume file
        
    Returns:
        True if valid cache exists
    """
    if not os.path.exists(resume_path):
        return False
    
    json_path, bullets_path = _get_cache_paths(resume_path)
    
    # Both cache files must exist
    if not (json_path.exists() and bullets_path.exists()):
        return False
    
    # Cache files should be newer than source file
    try:
        source_mtime = os.path.getmtime(resume_path)
        json_mtime = os.path.getmtime(json_path)
        bullets_mtime = os.path.getmtime(bullets_path)
        
        return json_mtime >= source_mtime and bullets_mtime >= source_mtime
    except OSError:
        return False


def load_resume_cache(resume_path: str) -> Optional[Tuple[Dict[str, Any], List[str]]]:
    """Load cached resume data if available.
    
    Args:
        resume_path: Path to resume file
        
    Returns:
        Tuple of (resume_json, resume_bullets) or None if not cached
    """
    if not is_cache_valid(resume_path):
        return None
    
    json_path, bullets_path = _get_cache_paths(resume_path)
    
    try:
        # Load JSON data
        with open(json_path, 'r', encoding='utf-8') as f:
            resume_json = json.load(f)
        
        # Load bullets
        with open(bullets_path, 'r', encoding='utf-8') as f:
            resume_bullets = [line.strip() for line in f if line.strip()]
        
        logger.info(f"Loaded resume cache for {Path(resume_path).name}")
        return resume_json, resume_bullets
        
    except Exception as e:
        logger.warning(f"Failed to load cache for {resume_path}: {e}")
        return None


def save_resume_cache(resume_path: str, resume_json: Dict[str, Any], resume_bullets: List[str]) -> bool:
    """Save resume data to cache.
    
    Args:
        resume_path: Path to resume file
        resume_json: Parsed resume JSON data
        resume_bullets: Extracted bullet points
        
    Returns:
        True if saved successfully
    """
    try:
        _ensure_cache_dirs()
        json_path, bullets_path = _get_cache_paths(resume_path)
        
        # Save JSON data
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(resume_json, f, indent=2, ensure_ascii=False)
        
        # Save bullets
        with open(bullets_path, 'w', encoding='utf-8') as f:
            for bullet in resume_bullets:
                f.write(f"{bullet}\n")
        
        logger.info(f"Cached resume data for {Path(resume_path).name}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to save cache for {resume_path}: {e}")
        return False


def clear_resume_cache(resume_path: Optional[str] = None) -> int:
    """Clear resume cache files.
    
    Args:
        resume_path: Specific resume to clear, or None for all
        
    Returns:
        Number of files removed
    """
    if not RESUME_CACHE_DIR.exists():
        return 0
    
    removed_count = 0
    
    if resume_path:
        # Clear specific resume cache
        json_path, bullets_path = _get_cache_paths(resume_path)
        for path in [json_path, bullets_path]:
            if path.exists():
                try:
                    path.unlink()
                    removed_count += 1
                    logger.info(f"Removed cache file: {path}")
                except OSError as e:
                    logger.warning(f"Failed to remove {path}: {e}")
    else:
        # Clear all resume caches
        for cache_file in RESUME_CACHE_DIR.iterdir():
            try:
                cache_file.unlink()
                removed_count += 1
                logger.info(f"Removed cache file: {cache_file}")
            except OSError as e:
                logger.warning(f"Failed to remove {cache_file}: {e}")
    
    return removed_count


def get_cache_info() -> Dict[str, Any]:
    """Get information about cache usage.
    
    Returns:
        Dictionary with cache statistics
    """
    info = {
        "cache_dir": str(CACHE_DIR.absolute()),
        "resume_cache_dir": str(RESUME_CACHE_DIR.absolute()),
        "cache_exists": CACHE_DIR.exists(),
        "resume_cache_exists": RESUME_CACHE_DIR.exists(),
        "total_files": 0,
        "total_size_bytes": 0,
        "resume_files": []
    }
    
    if RESUME_CACHE_DIR.exists():
        for cache_file in RESUME_CACHE_DIR.iterdir():
            if cache_file.is_file():
                info["total_files"] += 1
                try:
                    size = cache_file.stat().st_size
                    info["total_size_bytes"] += size
                    
                    if cache_file.suffix == ".json":
                        info["resume_files"].append({
                            "name": cache_file.name,
                            "size_bytes": size,
                            "modified": cache_file.stat().st_mtime
                        })
                except OSError:
                    pass
    
    return info


def cleanup_stale_cache(max_age_days: int = 30) -> int:
    """Remove cache files older than specified age.
    
    Args:
        max_age_days: Maximum age in days
        
    Returns:
        Number of files removed
    """
    if not RESUME_CACHE_DIR.exists():
        return 0
    
    import time
    max_age_seconds = max_age_days * 24 * 60 * 60
    current_time = time.time()
    removed_count = 0
    
    for cache_file in RESUME_CACHE_DIR.iterdir():
        try:
            if current_time - cache_file.stat().st_mtime > max_age_seconds:
                cache_file.unlink()
                removed_count += 1
                logger.info(f"Removed stale cache file: {cache_file}")
        except OSError as e:
            logger.warning(f"Failed to check/remove {cache_file}: {e}")
    
    return removed_count