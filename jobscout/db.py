"""Database operations using SQLAlchemy Core."""

import logging
from datetime import datetime, timedelta
from typing import List, Optional

import sqlalchemy as sa
from sqlalchemy import MetaData, Table, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from .models import Application, Job, JobFilter

logger = logging.getLogger(__name__)

# Database metadata
metadata = MetaData()

# Jobs table
jobs_table = Table(
    "jobs",
    metadata,
    sa.Column("uid", sa.String, primary_key=True),
    sa.Column("source", sa.String, nullable=False),
    sa.Column("platform_id", sa.String, nullable=True),
    sa.Column("title", sa.String, nullable=False),
    sa.Column("company", sa.String, nullable=False),
    sa.Column("location", sa.String, nullable=True),
    sa.Column("is_remote", sa.Boolean, default=False),
    sa.Column("candidate_region", sa.String, nullable=True),
    sa.Column("url", sa.String, nullable=False),
    sa.Column("apply_url", sa.String, nullable=True),
    sa.Column("description", sa.Text, nullable=True),
    sa.Column("tags", sa.JSON, nullable=True),  # Store as JSON array
    sa.Column("posted_at", sa.DateTime, nullable=True),
    sa.Column("score", sa.Float, nullable=True),
    sa.Column("fit_label", sa.String, nullable=True),
    sa.Column("created_at", sa.DateTime, default=datetime.utcnow),
    sa.Column("updated_at", sa.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow),
)

# Applications table
applications_table = Table(
    "applications",
    metadata,
    sa.Column("job_uid", sa.String, primary_key=True),
    sa.Column("status", sa.String, default="applied"),
    sa.Column("applied_at", sa.DateTime, default=datetime.utcnow),
    sa.Column("notes", sa.Text, default=""),
    sa.Column("created_at", sa.DateTime, default=datetime.utcnow),
    sa.Column("updated_at", sa.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow),
    sa.ForeignKeyConstraint(["job_uid"], ["jobs.uid"], ondelete="CASCADE"),
)


class DatabaseError(Exception):
    """Database operation error."""


def init(engine: Engine) -> None:
    """Initialize database tables."""
    try:
        metadata.create_all(engine)
        logger.info("Database initialized successfully")
    except SQLAlchemyError as e:
        logger.error(f"Database initialization failed: {e}")
        raise DatabaseError(f"Failed to initialize database: {e}") from e


def already_applied(engine: Engine, uid: str) -> bool:
    """Check if job has already been applied to."""
    try:
        with engine.connect() as conn:
            query = select(applications_table.c.job_uid).where(
                applications_table.c.job_uid == uid
            )
            result = conn.execute(query).fetchone()
            return result is not None
    except SQLAlchemyError as e:
        logger.error(f"Error checking application status for {uid}: {e}")
        return False  # Conservative: assume not applied on error


def upsert_job(engine: Engine, job: Job) -> None:
    """Insert or update a job record."""
    try:
        # Convert Job model to dict for database
        job_data = job.model_dump(exclude_unset=True)
        
        # Convert datetime objects to ensure compatibility
        if job_data.get("created_at"):
            job_data["created_at"] = job_data["created_at"]
        if job_data.get("updated_at"):
            job_data["updated_at"] = job_data["updated_at"]
        if job_data.get("posted_at"):
            job_data["posted_at"] = job_data["posted_at"]
        
        # Convert URLs to strings
        if job_data.get("url"):
            job_data["url"] = str(job_data["url"])
        if job_data.get("apply_url"):
            job_data["apply_url"] = str(job_data["apply_url"])
        
        with engine.begin() as conn:
            # Check if job exists
            existing = conn.execute(
                select(jobs_table.c.uid).where(jobs_table.c.uid == job.uid)
            ).fetchone()
            
            if existing:
                # Update existing job (exclude created_at)
                update_data = {k: v for k, v in job_data.items() if k != "created_at"}
                update_data["updated_at"] = datetime.utcnow()
                
                conn.execute(
                    jobs_table.update()
                    .where(jobs_table.c.uid == job.uid)
                    .values(**update_data)
                )
                logger.debug(f"Updated job {job.uid}")
            else:
                # Insert new job
                conn.execute(jobs_table.insert().values(**job_data))
                logger.debug(f"Inserted job {job.uid}")
                
    except SQLAlchemyError as e:
        logger.error(f"Failed to upsert job {job.uid}: {e}")
        raise DatabaseError(f"Job upsert failed: {e}") from e


def upsert_application(engine: Engine, application: Application) -> None:
    """Insert or update an application record."""
    try:
        app_data = application.model_dump(exclude_unset=True)
        
        # Convert datetime objects
        if app_data.get("created_at"):
            app_data["created_at"] = app_data["created_at"]
        if app_data.get("updated_at"):
            app_data["updated_at"] = app_data["updated_at"]
        if app_data.get("applied_at"):
            app_data["applied_at"] = app_data["applied_at"]
        
        with engine.begin() as conn:
            # Check if application exists
            existing = conn.execute(
                select(applications_table.c.job_uid)
                .where(applications_table.c.job_uid == application.job_uid)
            ).fetchone()
            
            if existing:
                # Update existing application
                update_data = {k: v for k, v in app_data.items() if k != "created_at"}
                update_data["updated_at"] = datetime.utcnow()
                
                conn.execute(
                    applications_table.update()
                    .where(applications_table.c.job_uid == application.job_uid)
                    .values(**update_data)
                )
                logger.debug(f"Updated application {application.job_uid}")
            else:
                # Insert new application
                conn.execute(applications_table.insert().values(**app_data))
                logger.debug(f"Inserted application {application.job_uid}")
                
    except SQLAlchemyError as e:
        logger.error(f"Failed to upsert application {application.job_uid}: {e}")
        raise DatabaseError(f"Application upsert failed: {e}") from e


def mark_applied(
    engine: Engine, 
    uid: str, 
    applied_at: Optional[datetime] = None, 
    notes: str = ""
) -> None:
    """Mark a job as applied to."""
    if applied_at is None:
        applied_at = datetime.utcnow()
    
    try:
        # First check if job exists
        with engine.connect() as conn:
            job_exists = conn.execute(
                select(jobs_table.c.uid).where(jobs_table.c.uid == uid)
            ).fetchone()
            
            if not job_exists:
                raise DatabaseError(f"Job {uid} not found")
        
        # Create application record
        application = Application(
            job_uid=uid,
            status="applied",
            applied_at=applied_at,
            notes=notes
        )
        
        upsert_application(engine, application)
        logger.info(f"Marked job {uid} as applied")
        
    except DatabaseError:
        raise
    except Exception as e:
        logger.error(f"Failed to mark job {uid} as applied: {e}")
        raise DatabaseError(f"Mark applied failed: {e}") from e


def get_jobs(engine: Engine, filters: Optional[JobFilter] = None) -> List[Job]:
    """Get jobs with optional filtering."""
    try:
        with engine.connect() as conn:
            query = select(jobs_table)
            
            if filters:
                if filters.source:
                    query = query.where(jobs_table.c.source == filters.source)
                if filters.min_score is not None:
                    query = query.where(jobs_table.c.score >= filters.min_score)
                if filters.max_score is not None:
                    query = query.where(jobs_table.c.score <= filters.max_score)
                if filters.is_remote is not None:
                    query = query.where(jobs_table.c.is_remote == filters.is_remote)
                if filters.company:
                    query = query.where(jobs_table.c.company.ilike(f"%{filters.company}%"))
                if filters.location:
                    query = query.where(jobs_table.c.location.ilike(f"%{filters.location}%"))
                if filters.posted_after:
                    query = query.where(jobs_table.c.posted_at >= filters.posted_after)
                # TODO: Add tags filtering when implementing tag search
                
                query = query.limit(filters.limit)
            
            # Order by score descending, then by posted_at
            query = query.order_by(
                jobs_table.c.score.desc().nullslast(),
                jobs_table.c.posted_at.desc().nullslast()
            )
            
            result = conn.execute(query)
            jobs = []
            
            for row in result:
                job_dict = dict(row._mapping)
                # Convert tags back from JSON
                if job_dict.get("tags") is None:
                    job_dict["tags"] = []
                jobs.append(Job(**job_dict))
            
            return jobs
            
    except SQLAlchemyError as e:
        logger.error(f"Failed to get jobs: {e}")
        raise DatabaseError(f"Job retrieval failed: {e}") from e


def get_applications(engine: Engine, status: Optional[str] = None) -> List[Application]:
    """Get applications with optional status filtering."""
    try:
        with engine.connect() as conn:
            query = select(applications_table)
            
            if status:
                query = query.where(applications_table.c.status == status)
            
            query = query.order_by(applications_table.c.applied_at.desc())
            result = conn.execute(query)
            
            return [Application(**dict(row._mapping)) for row in result]
            
    except SQLAlchemyError as e:
        logger.error(f"Failed to get applications: {e}")
        raise DatabaseError(f"Application retrieval failed: {e}") from e


def get_recent_jobs(engine: Engine, days: int = 30) -> List[Job]:
    """Get recent jobs from the database.
    
    Args:
        engine: Database engine
        days: Number of days back to search
        
    Returns:
        List of recent jobs
    """
    try:
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        with engine.connect() as conn:
            query = select(jobs_table).where(
                jobs_table.c.posted_at >= cutoff_date
            ).order_by(jobs_table.c.posted_at.desc())
            
            result = conn.execute(query)
            jobs = []
            
            for row in result:
                try:
                    job = Job(**dict(row._mapping))
                    jobs.append(job)
                except Exception as e:
                    logger.warning(f"Failed to parse job row: {e}")
                    continue
            
            logger.debug(f"Retrieved {len(jobs)} recent jobs from last {days} days")
            return jobs
            
    except SQLAlchemyError as e:
        logger.error(f"Failed to get recent jobs: {e}")
        raise DatabaseError(f"Recent jobs retrieval failed: {e}") from e


def get_job_by_uid(engine: Engine, uid: str) -> Optional[Job]:
    """Get a single job by UID."""
    try:
        with engine.connect() as conn:
            query = select(jobs_table).where(jobs_table.c.uid == uid)
            result = conn.execute(query).fetchone()
            
            if result:
                job_dict = dict(result._mapping)
                if job_dict.get("tags") is None:
                    job_dict["tags"] = []
                return Job(**job_dict)
            
            return None
            
    except SQLAlchemyError as e:
        logger.error(f"Failed to get job {uid}: {e}")
        return None