"""Job search scheduling and automation."""

import logging
import os
from datetime import datetime
from typing import Optional

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from dotenv import load_dotenv

from .filters import ScoringConfig
from .run import JobScoutApp

load_dotenv()

logger = logging.getLogger(__name__)


class JobScheduler:
    """Automated job search scheduler."""
    
    def __init__(self, app: Optional[JobScoutApp] = None):
        self.app = app or JobScoutApp()
        self.scheduler = BlockingScheduler()
        
        # Default scoring config - customize as needed
        self.scoring_config = ScoringConfig(
            target_skills=[
                "python", "fastapi", "sqlalchemy", "postgresql", 
                "docker", "kubernetes", "aws", "machine learning",
                "django", "flask", "redis", "elasticsearch"
            ],
            target_experience=[
                "senior software engineer", "backend engineer", 
                "python developer", "ml engineer", "full stack"
            ],
            preferred_locations=["remote", "san francisco", "austin", "seattle", "boston"],
            preferred_companies=[
                "openai", "anthropic", "google", "microsoft", "apple",
                "stripe", "airbnb", "uber", "netflix", "spotify"
            ],
        )
    
    def run_scheduled_search(self) -> None:
        """Execute scheduled job search."""
        try:
            logger.info("Starting scheduled job search")
            start_time = datetime.now()
            
            recommendations = self.app.run_job_search(
                scoring_config=self.scoring_config,
                sync_notion=True,
                min_score=0.4
            )
            
            duration = datetime.now() - start_time
            
            logger.info(
                f"Scheduled search completed in {duration.total_seconds():.1f}s. "
                f"Found {len(recommendations)} recommendations."
            )
            
            # Log top jobs for monitoring
            for job in recommendations[:5]:
                logger.info(
                    f"Top job: {job.title} at {job.company} "
                    f"(score: {job.score:.3f})"
                )
            
        except Exception as e:
            logger.error(f"Scheduled job search failed: {e}")
            # Don't re-raise to keep scheduler running
    
    def add_daily_search(self, hour: int = 9, minute: int = 0) -> None:
        """Schedule daily job search."""
        self.scheduler.add_job(
            func=self.run_scheduled_search,
            trigger=CronTrigger(hour=hour, minute=minute),
            id="daily_job_search",
            name="Daily Job Search",
            replace_existing=True,
        )
        logger.info(f"Scheduled daily job search at {hour:02d}:{minute:02d}")
    
    def add_hourly_search(self, minute: int = 0) -> None:
        """Schedule hourly job search."""
        self.scheduler.add_job(
            func=self.run_scheduled_search,
            trigger=CronTrigger(minute=minute),
            id="hourly_job_search", 
            name="Hourly Job Search",
            replace_existing=True,
        )
        logger.info(f"Scheduled hourly job search at minute {minute}")
    
    def add_weekly_search(self, day_of_week: int = 1, hour: int = 9) -> None:
        """Schedule weekly job search.
        
        Args:
            day_of_week: 0=Monday, 1=Tuesday, etc.
            hour: Hour of day (24-hour format)
        """
        self.scheduler.add_job(
            func=self.run_scheduled_search,
            trigger=CronTrigger(day_of_week=day_of_week, hour=hour),
            id="weekly_job_search",
            name="Weekly Job Search", 
            replace_existing=True,
        )
        
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        logger.info(f"Scheduled weekly job search on {days[day_of_week]} at {hour:02d}:00")
    
    def start(self) -> None:
        """Start the scheduler."""
        try:
            logger.info("Starting job scheduler")
            logger.info(f"Scheduled jobs: {[job.name for job in self.scheduler.get_jobs()]}")
            self.scheduler.start()
            
        except KeyboardInterrupt:
            logger.info("Scheduler interrupted by user")
            self.scheduler.shutdown()
        except Exception as e:
            logger.error(f"Scheduler failed: {e}")
            raise
    
    def stop(self) -> None:
        """Stop the scheduler."""
        logger.info("Stopping job scheduler")
        self.scheduler.shutdown()


def main():
    """CLI entry point for scheduler."""
    
    # Get schedule configuration from environment
    schedule_type = os.getenv("SCHEDULE_TYPE", "daily").lower()
    schedule_hour = int(os.getenv("SCHEDULE_HOUR", "9"))
    schedule_minute = int(os.getenv("SCHEDULE_MINUTE", "0"))
    
    try:
        scheduler = JobScheduler()
        
        # Configure schedule based on environment
        if schedule_type == "hourly":
            scheduler.add_hourly_search(minute=schedule_minute)
        elif schedule_type == "weekly":
            day_of_week = int(os.getenv("SCHEDULE_DAY", "1"))  # Tuesday default
            scheduler.add_weekly_search(day_of_week=day_of_week, hour=schedule_hour)
        else:  # daily
            scheduler.add_daily_search(hour=schedule_hour, minute=schedule_minute)
        
        # Run once immediately if requested
        if os.getenv("RUN_IMMEDIATELY", "false").lower() == "true":
            logger.info("Running initial job search")
            scheduler.run_scheduled_search()
        
        # Start scheduler
        scheduler.start()
        
    except Exception as e:
        logger.error(f"Scheduler startup failed: {e}")
        raise


if __name__ == "__main__":
    main()