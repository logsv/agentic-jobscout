"""Pydantic models for job search data."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field, HttpUrl


class Job(BaseModel):
    """Job posting model."""
    
    # Unique identifier (source + platform_id)
    uid: str = Field(..., description="Unique job identifier")
    
    # Source information
    source: str = Field(..., description="Job board source (e.g., 'remotive', 'lever')")
    platform_id: Optional[str] = Field(None, description="ID from source platform")
    
    # Job details
    title: str = Field(..., description="Job title")
    company: str = Field(..., description="Company name")
    location: Optional[str] = Field(None, description="Job location")
    is_remote: bool = Field(False, description="Whether job is remote")
    candidate_region: Optional[str] = Field(None, description="Required candidate region")
    
    # URLs
    url: HttpUrl = Field(..., description="Job posting URL")
    apply_url: Optional[HttpUrl] = Field(None, description="Direct application URL")
    
    # Content
    description: Optional[str] = Field(None, description="Job description")
    tags: List[str] = Field(default_factory=list, description="Job tags/skills")
    
    # Metadata
    posted_at: Optional[datetime] = Field(None, description="When job was posted")
    
    # Scoring
    score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Relevance score")
    fit_label: Optional[str] = Field(None, description="Fit category (poor/fair/good/excellent)")
    
    # Timestamps
    created_at: Optional[datetime] = Field(default_factory=datetime.utcnow)
    updated_at: Optional[datetime] = Field(default_factory=datetime.utcnow)
    
    @classmethod
    def create_uid(cls, source: str, platform_id: str) -> str:
        """Generate unique identifier from source and platform ID."""
        return f"{source}_{platform_id}"
    
    def update_score(self, score: float, fit_label: str) -> None:
        """Update job score and fit label."""
        self.score = max(0.0, min(1.0, score))  # Clamp to [0, 1]
        self.fit_label = fit_label
        self.updated_at = datetime.utcnow()


class Application(BaseModel):
    """Job application tracking model."""
    
    job_uid: str = Field(..., description="Reference to job UID")
    status: str = Field("applied", description="Application status")
    applied_at: datetime = Field(default_factory=datetime.utcnow)
    notes: str = Field("", description="Application notes")
    
    # Timestamps
    created_at: Optional[datetime] = Field(default_factory=datetime.utcnow)
    updated_at: Optional[datetime] = Field(default_factory=datetime.utcnow)


class JobFilter(BaseModel):
    """Filters for job queries."""
    
    source: Optional[str] = None
    min_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    max_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    is_remote: Optional[bool] = None
    company: Optional[str] = None
    location: Optional[str] = None
    tags: Optional[List[str]] = None
    posted_after: Optional[datetime] = None
    limit: int = Field(100, gt=0, le=1000)


class ScoringConfig(BaseModel):
    """Configuration for job scoring."""
    
    target_skills: List[str] = Field(default_factory=list)
    target_experience: List[str] = Field(default_factory=list)
    preferred_locations: List[str] = Field(default_factory=list)
    preferred_companies: List[str] = Field(default_factory=list)
    
    # Weights (must sum to 1.0)
    skills_weight: float = Field(0.4, ge=0.0, le=1.0)
    experience_weight: float = Field(0.3, ge=0.0, le=1.0)
    location_weight: float = Field(0.2, ge=0.0, le=1.0)
    company_weight: float = Field(0.1, ge=0.0, le=1.0)
    
    def validate_weights(self) -> None:
        """Ensure weights sum to 1.0."""
        total = self.skills_weight + self.experience_weight + self.location_weight + self.company_weight
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Weights must sum to 1.0, got {total}")


# Common fit labels
FIT_LABELS = {
    "poor": (0.0, 0.3),
    "fair": (0.3, 0.5),
    "good": (0.5, 0.8),
    "excellent": (0.8, 1.0),
}


def score_to_fit_label(score: float) -> str:
    """Convert numeric score to fit label."""
    for label, (min_score, max_score) in FIT_LABELS.items():
        if min_score <= score < max_score:
            return label
    return "excellent" if score >= 0.8 else "poor"