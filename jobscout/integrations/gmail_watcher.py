"""Gmail integration for tracking job application confirmations."""

import base64
import json
import logging
import os
import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from difflib import SequenceMatcher
from email.mime.text import MIMEText
from pydantic import BaseModel
from sqlalchemy.engine import Engine

try:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    GMAIL_AVAILABLE = True
except ImportError:
    GMAIL_AVAILABLE = False

from ..db import mark_applied, get_recent_jobs
from ..models import Job

logger = logging.getLogger(__name__)

# Gmail API scopes
SCOPES = [
    'https://www.googleapis.com/auth/gmail.readonly',
    'https://www.googleapis.com/auth/gmail.modify'
]

# Default search queries for application confirmations
DEFAULT_QUERIES = {
    'application_received': 'newer_than:14d (("Application received") OR ("Thanks for applying") OR ("We received your application") OR subject:("Application Confirmation"))',
    'interview_scheduled': 'newer_than:7d (("interview scheduled") OR ("next steps") OR ("phone screen") OR subject:("Interview"))',
    'rejection': 'newer_than:30d (("unfortunately") OR ("not moving forward") OR ("other candidates") OR subject:("Application Status"))'
}

# Known job board and company email patterns
KNOWN_SENDERS = {
    'greenhouse.io': 'greenhouse',
    'lever.co': 'lever', 
    'ashbyhq.com': 'ashby',
    'workday.com': 'workday',
    'bamboohr.com': 'bamboo',
    'smartrecruiters.com': 'smartrecruiters',
    'jobvite.com': 'jobvite',
    'icims.com': 'icims',
    'noreply': 'generic',
    'no-reply': 'generic',
    'donotreply': 'generic',
    'automated': 'generic'
}

# Common job board domains for link detection
JOB_BOARD_DOMAINS = [
    'greenhouse.io',
    'lever.co', 
    'ashbyhq.com',
    'jobs.lever.co',
    'boards.greenhouse.io',
    'apply.workable.com',
    'careers.',
    'jobs.'
]


class MessageLite(BaseModel):
    """Lightweight Gmail message representation."""
    
    id: str
    thread_id: str
    subject: str
    sender: str
    date: datetime
    snippet: str
    body_text: Optional[str] = None
    body_html: Optional[str] = None


class JobApplication(BaseModel):
    """Parsed job application from email."""
    
    company: str
    title: Optional[str] = None
    applied_at: datetime
    source_guess: str
    thread_id: str
    message_id: str
    confidence: float = 0.0


class GmailWatcherError(Exception):
    """Gmail watcher error."""


class GmailWatcher:
    """Gmail integration for tracking job applications."""
    
    def __init__(
        self,
        client_secret_path: Optional[str] = None,
        token_path: Optional[str] = None,
        engine: Optional[Engine] = None
    ):
        """Initialize Gmail watcher.
        
        Args:
            client_secret_path: Path to Google client secret JSON
            token_path: Path to store OAuth token
            engine: Database engine for job matching
        """
        if not GMAIL_AVAILABLE:
            raise GmailWatcherError("Google API packages not installed. Run: pip install google-auth google-auth-oauthlib google-api-python-client")
        
        self.client_secret_path = client_secret_path or os.getenv("GOOGLE_CLIENT_SECRET_PATH")
        self.token_path = token_path or os.getenv("GOOGLE_TOKEN_PATH", "token.json")
        self.engine = engine
        
        if not self.client_secret_path:
            raise GmailWatcherError("GOOGLE_CLIENT_SECRET_PATH not configured")
        
        self.service = None
        self._authenticate()
    
    def _authenticate(self) -> None:
        """Authenticate with Gmail API using OAuth2."""
        creds = None
        
        # Load existing token
        if os.path.exists(self.token_path):
            try:
                creds = Credentials.from_authorized_user_file(self.token_path, SCOPES)
            except Exception as e:
                logger.warning(f"Failed to load existing token: {e}")
        
        # Refresh or get new credentials
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                    logger.info("Refreshed Gmail credentials")
                except Exception as e:
                    logger.warning(f"Failed to refresh credentials: {e}")
                    creds = None
            
            if not creds:
                if not os.path.exists(self.client_secret_path):
                    raise GmailWatcherError(f"Client secret file not found: {self.client_secret_path}")
                
                flow = InstalledAppFlow.from_client_secrets_file(
                    self.client_secret_path, SCOPES
                )
                creds = flow.run_local_server(port=0)
                logger.info("Obtained new Gmail credentials")
            
            # Save credentials
            try:
                with open(self.token_path, 'w') as token:
                    token.write(creds.to_json())
                logger.info(f"Saved credentials to {self.token_path}")
            except Exception as e:
                logger.error(f"Failed to save credentials: {e}")
        
        # Build Gmail service
        try:
            self.service = build('gmail', 'v1', credentials=creds)
            logger.info("Gmail service authenticated successfully")
        except Exception as e:
            raise GmailWatcherError(f"Failed to build Gmail service: {e}")
    
    def search_inbox(
        self,
        query: str,
        newer_than_days: int = 14,
        max_results: int = 100
    ) -> List[MessageLite]:
        """Search Gmail inbox for messages.
        
        Args:
            query: Gmail search query
            newer_than_days: Only search messages newer than this many days
            max_results: Maximum messages to return
            
        Returns:
            List of lightweight message objects
        """
        if not self.service:
            raise GmailWatcherError("Gmail service not authenticated")
        
        # Add date filter to query if not already present
        if 'newer_than:' not in query:
            query = f'newer_than:{newer_than_days}d {query}'
        
        try:
            logger.info(f"Searching Gmail with query: {query}")
            
            # Search for messages
            results = self.service.users().messages().list(
                userId='me',
                q=query,
                maxResults=max_results
            ).execute()
            
            message_ids = results.get('messages', [])
            logger.info(f"Found {len(message_ids)} matching messages")
            
            # Fetch message details
            messages = []
            for msg_ref in message_ids:
                try:
                    message = self._fetch_message(msg_ref['id'])
                    if message:
                        messages.append(message)
                except Exception as e:
                    logger.warning(f"Failed to fetch message {msg_ref['id']}: {e}")
                    continue
            
            logger.info(f"Successfully fetched {len(messages)} messages")
            return messages
            
        except Exception as e:
            logger.error(f"Gmail search failed: {e}")
            raise GmailWatcherError(f"Search failed: {e}")
    
    def _fetch_message(self, message_id: str) -> Optional[MessageLite]:
        """Fetch detailed message information.
        
        Args:
            message_id: Gmail message ID
            
        Returns:
            MessageLite object or None if failed
        """
        try:
            message = self.service.users().messages().get(
                userId='me',
                id=message_id,
                format='full'
            ).execute()
            
            # Extract headers
            headers = {h['name']: h['value'] for h in message['payload'].get('headers', [])}
            
            # Parse date
            date_str = headers.get('Date', '')
            try:
                # Parse RFC 2822 date format
                from email.utils import parsedate_to_datetime
                date = parsedate_to_datetime(date_str)
            except Exception:
                # Fallback to current time
                date = datetime.now()
            
            # Extract body text
            body_text, body_html = self._extract_body(message['payload'])
            
            return MessageLite(
                id=message['id'],
                thread_id=message['threadId'],
                subject=headers.get('Subject', ''),
                sender=headers.get('From', ''),
                date=date,
                snippet=message.get('snippet', ''),
                body_text=body_text,
                body_html=body_html
            )
            
        except Exception as e:
            logger.warning(f"Failed to fetch message {message_id}: {e}")
            return None
    
    def _extract_body(self, payload: Dict) -> Tuple[Optional[str], Optional[str]]:
        """Extract text and HTML body from message payload.
        
        Args:
            payload: Gmail message payload
            
        Returns:
            Tuple of (text_body, html_body)
        """
        text_body = None
        html_body = None
        
        def extract_part(part):
            nonlocal text_body, html_body
            
            mime_type = part.get('mimeType', '')
            
            if mime_type == 'text/plain' and not text_body:
                data = part.get('body', {}).get('data', '')
                if data:
                    text_body = base64.urlsafe_b64decode(data).decode('utf-8', errors='ignore')
            
            elif mime_type == 'text/html' and not html_body:
                data = part.get('body', {}).get('data', '')
                if data:
                    html_body = base64.urlsafe_b64decode(data).decode('utf-8', errors='ignore')
            
            # Recursively process multipart messages
            if 'parts' in part:
                for subpart in part['parts']:
                    extract_part(subpart)
        
        extract_part(payload)
        return text_body, html_body
    
    def parse_message(self, message: MessageLite) -> Optional[JobApplication]:
        """Parse job application details from email message.
        
        Args:
            message: Gmail message to parse
            
        Returns:
            Parsed job application or None
        """
        try:
            # Extract company from sender
            company = self._extract_company(message.sender, message.body_text or message.snippet)
            if not company:
                logger.debug(f"Could not extract company from message {message.id}")
                return None
            
            # Extract job title
            title = self._extract_job_title(message.subject, message.body_text or message.snippet)
            
            # Determine source
            source_guess = self._guess_source(message.sender, message.body_text or message.snippet)
            
            # Calculate confidence score
            confidence = self._calculate_confidence(message, company, title, source_guess)
            
            return JobApplication(
                company=company,
                title=title,
                applied_at=message.date,
                source_guess=source_guess,
                thread_id=message.thread_id,
                message_id=message.id,
                confidence=confidence
            )
            
        except Exception as e:
            logger.warning(f"Failed to parse message {message.id}: {e}")
            return None
    
    def _extract_company(self, sender: str, body: str) -> Optional[str]:
        """Extract company name from email sender and body.
        
        Args:
            sender: Email sender
            body: Email body text
            
        Returns:
            Company name or None
        """
        # Extract from sender email domain
        sender_lower = sender.lower()
        
        # Remove common sender patterns
        email_match = re.search(r'<([^>]+)>', sender)
        if email_match:
            email = email_match.group(1)
        else:
            email = sender
        
        # Extract domain
        domain_match = re.search(r'@([^.\s]+(?:\.[^.\s]+)*)', email)
        if domain_match:
            full_domain = domain_match.group(1).lower()
            domain_parts = full_domain.split('.')
            
            # Skip generic domains and job board domains
            generic_domains = ['gmail', 'outlook', 'yahoo', 'hotmail', 'noreply', 'donotreply']
            job_board_indicators = ['greenhouse', 'lever', 'ashby', 'workable', 'jobvite', 'smartrecruiters', 'bamboohr', 'boards', 'jobs', 'careers', 'jobboard']
            
            is_job_board = any(ind in full_domain for ind in job_board_indicators)
            is_generic = any(gen in full_domain for gen in generic_domains)
            
            if not is_generic and not is_job_board:
                # Use the main domain part (e.g., techcorp from techcorp.com or recruiting.techcorp.com)
                if len(domain_parts) >= 2:
                    return domain_parts[-2].title()
                return domain_parts[0].title()
        
        # Try to extract from sender name
        name_match = re.search(r'^([^<@]+)', sender.strip())
        if name_match:
            name = name_match.group(1).strip()
            name_lower = name.lower()
            
            # Look for company indicators
            keywords = ['team', 'talent', 'recruiting', 'careers', 'recruitment']
            
            # Find the earliest occurrence of any keyword
            earliest_idx = len(name)
            found_keyword = False
            
            for keyword in keywords:
                idx = name_lower.find(keyword)
                if idx != -1 and idx < earliest_idx:
                    earliest_idx = idx
                    found_keyword = True
            
            if found_keyword:
                company = name[:earliest_idx].strip()
                if company:
                    return company
            
            # If no keywords found but name looks like a company (not just a person's name)
            # This is hard to determine, but maybe just return the name if it's not an email
            if '@' not in name:
                return name
        
        # Try to extract from body text
        if body:
            # Look for "at Company" patterns
            company_patterns = [
                r'position at ([A-Z][a-zA-Z\s&]+?)(?:\s|\.|\n|,|!)',
                r'role at ([A-Z][a-zA-Z\s&]+?)(?:\s|\.|\n|,|!)',
                r'opportunity at ([A-Z][a-zA-Z\s&]+?)(?:\s|\.|\n|,|!)',
                r'team at ([A-Z][a-zA-Z\s&]+?)(?:\s|\.|\n|,|!)',
                r'([A-Z][a-zA-Z\s&]+?) is excited',
                r'([A-Z][a-zA-Z\s&]+?) team',
                r'join ([A-Z][a-zA-Z\s&]+?)(?:\s|\.|\n|,|!)'
            ]
            
            for pattern in company_patterns:
                match = re.search(pattern, body[:500])  # Search first 500 chars
                if match:
                    company = match.group(1).strip()
                    # Filter out common false positives
                    if len(company) > 2 and company.lower() not in ['the', 'our', 'this', 'your']:
                        return company
        
        return None
    
    def _extract_job_title(self, subject: str, body: str) -> Optional[str]:
        """Extract job title from email subject and body.
        
        Args:
            subject: Email subject
            body: Email body text
            
        Returns:
            Job title or None
        """
        # Try subject line first
        subject_patterns = [
            r'for (?:the )?([^-\n]+?)(?: position| role| at)',
            r'([^-\n]+?) (?:application|position|role)',
            r'Application.+?for.+?([A-Z][a-zA-Z\s]+?)(?:\s|$|\.)',
            r'([A-Z][a-zA-Z\s]+?) - Application'
        ]
        
        for pattern in subject_patterns:
            match = re.search(pattern, subject, re.IGNORECASE)
            if match:
                title = match.group(1).strip()
                if len(title) > 3:
                    return title
        
        # Try body text
        if body:
            body_patterns = [
                r'for (?:the )?([A-Z][a-zA-Z\s]+?) position',
                r'for (?:the )?([A-Z][a-zA-Z\s]+?) role',
                r'applying for.+?([A-Z][a-zA-Z\s]+?)(?:\s|\.|\n)',
                r'([A-Z][a-zA-Z\s]+?) application',
                r'position of ([A-Z][a-zA-Z\s]+?)(?:\s|\.|\n)'
            ]
            
            for pattern in body_patterns:
                match = re.search(pattern, body[:500])
                if match:
                    title = match.group(1).strip()
                    if len(title) > 3:
                        return title
        
        return None
    
    def _guess_source(self, sender: str, body: str) -> str:
        """Guess the job application source.
        
        Args:
            sender: Email sender
            body: Email body text
            
        Returns:
            Source identifier
        """
        sender_lower = sender.lower()
        
        # Check known senders
        for domain, source in KNOWN_SENDERS.items():
            if domain in sender_lower:
                return source
        
        # Check body for job board links
        if body:
            body_lower = body.lower()
            for domain in JOB_BOARD_DOMAINS:
                if domain in body_lower:
                    if 'greenhouse' in domain:
                        return 'greenhouse'
                    elif 'lever' in domain:
                        return 'lever'
                    elif 'ashby' in domain:
                        return 'ashby'
                    elif 'workable' in domain:
                        return 'workable'
                    else:
                        return 'job_board'
        
        return 'unknown'
    
    def _calculate_confidence(
        self,
        message: MessageLite,
        company: Optional[str],
        title: Optional[str],
        source: str
    ) -> float:
        """Calculate confidence score for parsed application.
        
        Args:
            message: Gmail message
            company: Extracted company
            title: Extracted job title
            source: Guessed source
            
        Returns:
            Confidence score 0.0-1.0
        """
        score = 0.0
        
        # Base score for having key information
        if company:
            score += 0.4
        if title:
            score += 0.3
        
        # Boost for known sources
        if source in ['greenhouse', 'lever', 'ashby']:
            score += 0.2
        elif source != 'unknown':
            score += 0.1
        
        # Check for application confirmation keywords
        text = (message.subject + ' ' + (message.body_text or message.snippet)).lower()
        confirmation_keywords = [
            'application received', 'thanks for applying', 'we received your application',
            'application confirmation', 'successfully submitted', 'application submitted'
        ]
        
        for keyword in confirmation_keywords:
            if keyword in text:
                score += 0.1
                break
        
        return min(score, 1.0)
    
    def resolve_job_uid(self, application: JobApplication) -> Optional[str]:
        """Resolve job UID by fuzzy matching against recent jobs.
        
        Args:
            application: Parsed job application
            
        Returns:
            Matched job UID or None
        """
        if not self.engine:
            logger.warning("No database engine configured for job matching")
            return None
        
        try:
            # Get recent jobs from database (last 30 days)
            recent_jobs = get_recent_jobs(self.engine, days=30)
            
            if not recent_jobs:
                logger.debug("No recent jobs found for matching")
                return None
            
            best_match = None
            best_score = 0.0
            
            for job in recent_jobs:
                score = self._calculate_job_similarity(application, job)
                
                if score > best_score and score > 0.6:  # Minimum threshold
                    best_score = score
                    best_match = job
            
            if best_match:
                logger.info(f"Matched application to job {best_match.uid} (score: {best_score:.3f})")
                return best_match.uid
            else:
                logger.debug(f"No matching job found for {application.company} (best score: {best_score:.3f})")
                return None
                
        except Exception as e:
            logger.error(f"Failed to resolve job UID: {e}")
            return None
    
    def _calculate_job_similarity(self, application: JobApplication, job: Job) -> float:
        """Calculate similarity between application and job.
        
        Args:
            application: Parsed application
            job: Job from database
            
        Returns:
            Similarity score 0.0-1.0
        """
        score = 0.0
        
        # Company name similarity (weighted heavily)
        if application.company and job.company:
            company_sim = SequenceMatcher(
                None,
                application.company.lower(),
                job.company.lower()
            ).ratio()
            score += company_sim * 0.6
        
        # Job title similarity
        if application.title and job.title:
            title_sim = SequenceMatcher(
                None,
                application.title.lower(),
                job.title.lower()
            ).ratio()
            score += title_sim * 0.3
        
        # Time proximity (applications typically happen within 7 days of job posting)
        if job.posted_at and application.applied_at:
            time_diff = abs((application.applied_at - job.posted_at).days)
            if time_diff <= 7:
                time_score = 1.0 - (time_diff / 7.0)
                score += time_score * 0.1
        
        return score
    
    def mark_job_applied(
        self,
        job_uid: str,
        applied_at: datetime,
        thread_id: str,
        notes: Optional[str] = None
    ) -> bool:
        """Mark job as applied in database.
        
        Args:
            job_uid: Job unique identifier
            applied_at: Application timestamp
            thread_id: Gmail thread ID
            notes: Additional notes
            
        Returns:
            True if successful
        """
        if not self.engine:
            logger.warning("No database engine configured")
            return False
        
        try:
            # Prepare notes with Gmail thread ID
            full_notes = f"Gmail thread: {thread_id}"
            if notes:
                full_notes += f"\n{notes}"
            
            # Mark as applied in database
            success = mark_applied(self.engine, job_uid, applied_at, full_notes)
            
            if success:
                logger.info(f"Marked job {job_uid} as applied")
            else:
                logger.warning(f"Failed to mark job {job_uid} as applied")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to mark job applied: {e}")
            return False
    
    def add_gmail_label(self, thread_id: str, label_name: str = "JobScout/Applied") -> bool:
        """Add label to Gmail thread.
        
        Args:
            thread_id: Gmail thread ID
            label_name: Label name to add
            
        Returns:
            True if successful
        """
        if not self.service:
            logger.warning("Gmail service not authenticated")
            return False
        
        try:
            # Get or create label
            label_id = self._get_or_create_label(label_name)
            if not label_id:
                return False
            
            # Add label to thread
            self.service.users().threads().modify(
                userId='me',
                id=thread_id,
                body={'addLabelIds': [label_id]}
            ).execute()
            
            logger.info(f"Added label '{label_name}' to thread {thread_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add Gmail label: {e}")
            return False
    
    def _get_or_create_label(self, label_name: str) -> Optional[str]:
        """Get or create Gmail label.
        
        Args:
            label_name: Label name
            
        Returns:
            Label ID or None
        """
        try:
            # List existing labels
            results = self.service.users().labels().list(userId='me').execute()
            labels = results.get('labels', [])
            
            # Check if label exists
            for label in labels:
                if label['name'] == label_name:
                    return label['id']
            
            # Create new label
            label_object = {
                'name': label_name,
                'labelListVisibility': 'labelShow',
                'messageListVisibility': 'show'
            }
            
            created_label = self.service.users().labels().create(
                userId='me',
                body=label_object
            ).execute()
            
            logger.info(f"Created Gmail label: {label_name}")
            return created_label['id']
            
        except Exception as e:
            logger.error(f"Failed to get/create label {label_name}: {e}")
            return None
    
    def process_applications(
        self,
        query: Optional[str] = None,
        newer_than_days: int = 14,
        auto_mark: bool = True
    ) -> List[JobApplication]:
        """Process job application confirmations from Gmail.
        
        Args:
            query: Gmail search query (uses default if None)
            newer_than_days: Search messages newer than this many days
            auto_mark: Automatically mark matched jobs as applied
            
        Returns:
            List of processed applications
        """
        if query is None:
            query = DEFAULT_QUERIES['application_received']
        
        try:
            # Search for application emails
            messages = self.search_inbox(query, newer_than_days)
            logger.info(f"Processing {len(messages)} application emails")
            
            applications = []
            
            for message in messages:
                # Parse application details
                application = self.parse_message(message)
                if not application:
                    continue
                
                # Skip low confidence matches
                if application.confidence < 0.5:
                    logger.debug(f"Skipping low confidence application: {application.company} ({application.confidence:.2f})")
                    continue
                
                applications.append(application)
                
                if auto_mark:
                    # Try to match against database jobs
                    job_uid = self.resolve_job_uid(application)
                    
                    if job_uid:
                        # Mark as applied
                        success = self.mark_job_applied(
                            job_uid=job_uid,
                            applied_at=application.applied_at,
                            thread_id=application.thread_id,
                            notes=f"Auto-detected from Gmail: {application.company}"
                        )
                        
                        if success:
                            # Add Gmail label
                            self.add_gmail_label(application.thread_id)
                    else:
                        logger.info(f"No matching job found for application: {application.company} - {application.title}")
            
            logger.info(f"Processed {len(applications)} job applications")
            return applications
            
        except Exception as e:
            logger.error(f"Failed to process applications: {e}")
            raise GmailWatcherError(f"Processing failed: {e}")


def create_gmail_watcher(engine: Optional[Engine] = None) -> GmailWatcher:
    """Create Gmail watcher with environment configuration.
    
    Args:
        engine: Database engine for job matching
        
    Returns:
        Configured GmailWatcher instance
    """
    return GmailWatcher(engine=engine)


def test_gmail_connection() -> bool:
    """Test Gmail API connection.
    
    Returns:
        True if connection successful
    """
    try:
        watcher = create_gmail_watcher()
        # Try a simple search
        messages = watcher.search_inbox("is:inbox", newer_than_days=1, max_results=1)
        logger.info("Gmail connection test successful")
        return True
    except Exception as e:
        logger.error(f"Gmail connection test failed: {e}")
        return False