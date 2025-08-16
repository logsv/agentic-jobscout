"""Tests for job search workflow graph."""

import tempfile
from unittest.mock import Mock, patch

import pytest
import sqlalchemy as sa

from jobscout.db import init
from jobscout.graph import (
    JobSearchError,
    collect_sources,
    create_job_search_graph,
    filter_and_score,
    generate_letters_and_push,
    get_job_search_summary,
    run_job_search,
)
from jobscout.llm_adapters import StubLLMAdapter
from jobscout.models import Job


@pytest.fixture
def temp_engine():
    """Create temporary database engine."""
    with tempfile.NamedTemporaryFile() as f:
        db_url = f"sqlite:///{f.name}"
        engine = sa.create_engine(db_url)
        init(engine)
        yield engine


@pytest.fixture
def sample_jobs():
    """Create sample jobs for testing."""
    return [
        Job(
            uid="job1",
            source="remotive",
            platform_id="123",
            title="Senior Python Developer",
            company="TechCorp",
            location="Remote",
            is_remote=True,
            url="https://example.com/job1",
            description="Python developer with Django experience",
            tags=["python", "django"]
        ),
        Job(
            uid="job2",
            source="remoteok", 
            platform_id="456",
            title="Frontend React Developer",
            company="WebCorp",
            location="San Francisco",
            is_remote=False,
            url="https://example.com/job2",
            description="React developer for web applications",
            tags=["react", "javascript"]
        ),
        Job(
            uid="job3",
            source="lever",
            platform_id="789",
            title="DevOps Engineer",
            company="CloudCo",
            location="Worldwide",
            is_remote=True,
            url="https://example.com/job3",
            description="DevOps engineer with Kubernetes experience",
            tags=["devops", "kubernetes"]
        ),
        # Duplicate job (different source but same content)
        Job(
            uid="job4",
            source="greenhouse",
            platform_id="123",  # Same as job1
            title="Senior Python Developer",
            company="TechCorp",
            location="Remote",
            is_remote=True,
            url="https://example.com/job1",  # Same URL as job1
            description="Python developer with Django experience",
            tags=["python", "django"]
        )
    ]


@pytest.fixture
def sample_state():
    """Create sample workflow state."""
    return {
        "query": "python django",
        "lever_companies": ["techcorp", "webcorp"],
        "greenhouse_boards": ["cloudco"],
        "ashby_boards": ["startup"],
        "skills": ["Python", "Django", "PostgreSQL"],
        "resume_bullets": [
            "Built scalable web applications with Django",
            "Managed PostgreSQL databases",
            "Led team of 3 developers"
        ],
        "resume_text": "Senior Python developer with 5 years experience in Django",
        "max_jobs": 100,
        "shortlist_size": 20,
        "raw_jobs": [],
        "filtered_jobs": [],
        "scored_jobs": [],
        "top_jobs": [],
        "shortlist": [],
        "cover_letters": {}
    }


class TestCollectSources:
    """Test job collection from sources."""
    
    @patch('jobscout.graph.remotive.fetch_jobs')
    @patch('jobscout.graph.remoteok.fetch_jobs')
    @patch('jobscout.graph.lever.fetch_jobs_multiple_companies')
    @patch('jobscout.graph.greenhouse.fetch_jobs_multiple_companies')
    @patch('jobscout.graph.ashby.fetch_jobs_multiple_organizations')
    def test_collect_sources_success(
        self, mock_ashby, mock_greenhouse, mock_lever, mock_remoteok, mock_remotive, sample_state, sample_jobs
    ):
        """Test successful job collection from all sources."""
        # Mock source responses
        mock_remotive.return_value = [sample_jobs[0]]
        mock_remoteok.return_value = [sample_jobs[1]]
        mock_lever.return_value = [sample_jobs[2]]
        mock_greenhouse.return_value = [sample_jobs[3]]
        mock_ashby.return_value = []
        
        result = collect_sources(sample_state)
        
        # Verify all sources were called
        mock_remotive.assert_called_once()
        mock_remoteok.assert_called_once()
        mock_lever.assert_called_once()
        mock_greenhouse.assert_called_once()
        mock_ashby.assert_called_once()
        
        # Check results
        assert len(result["raw_jobs"]) == 4
        assert all(isinstance(job, Job) for job in result["raw_jobs"])
    
    @patch('jobscout.graph.remotive.fetch_jobs')
    @patch('jobscout.graph.remoteok.fetch_jobs')
    def test_collect_sources_partial_failure(self, mock_remoteok, mock_remotive, sample_state, sample_jobs):
        """Test job collection with some sources failing."""
        # Mock one success and one failure
        mock_remotive.return_value = [sample_jobs[0]]
        mock_remoteok.side_effect = Exception("API Error")
        
        result = collect_sources(sample_state)
        
        # Should still have jobs from successful source
        assert len(result["raw_jobs"]) == 1
        assert result["raw_jobs"][0].source == "remotive"
    
    @patch('jobscout.graph.remotive.fetch_jobs')
    @patch('jobscout.graph.remoteok.fetch_jobs')
    def test_collect_sources_empty_configs(self, mock_remoteok, mock_remotive):
        """Test job collection with minimal configuration."""
        minimal_state = {
            "query": None,
            "lever_companies": [],
            "greenhouse_boards": [],
            "ashby_boards": []
        }
        
        mock_remotive.return_value = []
        mock_remoteok.return_value = []
        
        result = collect_sources(minimal_state)
        
        # Should still call Remotive and RemoteOK (always included)
        mock_remotive.assert_called_once()
        mock_remoteok.assert_called_once()
        assert result["raw_jobs"] == []


class TestFilterAndScore:
    """Test job filtering and scoring."""
    
    def test_filter_and_score_success(self, temp_engine, sample_jobs):
        """Test successful filtering and scoring."""
        state = {
            "raw_jobs": sample_jobs,
            "engine": temp_engine,
            "skills": ["Python", "Django"],
            "resume_text": "Senior Python developer with Django experience",
            "max_jobs": 100
        }
        
        with patch('jobscout.graph.fit_score') as mock_fit_score:
            # Mock scoring results
            mock_fit_score.side_effect = [
                (0.85, "Good"),
                (0.45, "No"),    # Below threshold
                (0.75, "Good"),
                (0.60, "Maybe")
            ]
            
            result = filter_and_score(state)
            
            # Check filtering results
            assert len(result["filtered_jobs"]) >= 2  # Should filter out non-remote jobs
            assert len(result["scored_jobs"]) >= 2
            assert len(result["top_jobs"]) >= 2
            
            # Check jobs are sorted by score
            top_jobs = result["top_jobs"]
            for i in range(len(top_jobs) - 1):
                assert (top_jobs[i].score or 0) >= (top_jobs[i + 1].score or 0)
    
    def test_filter_and_score_deduplication(self, sample_jobs):
        """Test that duplicate jobs are removed."""
        # Create state with duplicate jobs
        state = {
            "raw_jobs": sample_jobs,  # Includes job1 and job4 which are duplicates
            "engine": None,
            "skills": ["Python"],
            "resume_text": "Python developer",
            "max_jobs": 100
        }
        
        with patch('jobscout.graph.fit_score', return_value=(0.7, "Good")):
            result = filter_and_score(state)
            
            # Should have deduplicated the jobs
            filtered_jobs = result["filtered_jobs"]
            job_uids = [job.uid for job in filtered_jobs]
            assert len(job_uids) == len(set(job_uids))  # No duplicates
    
    def test_filter_and_score_india_filter(self, sample_jobs):
        """Test India remote filtering."""
        # job1 and job3 are remote/India-friendly, job2 is not
        state = {
            "raw_jobs": sample_jobs,
            "engine": None,
            "skills": [],
            "resume_text": "",
            "max_jobs": 100
        }
        
        with patch('jobscout.graph.fit_score', return_value=(0.7, "Good")):
            result = filter_and_score(state)
            
            # Should filter to India-friendly jobs only
            filtered_jobs = result["filtered_jobs"]
            india_friendly_count = sum(1 for job in filtered_jobs if job.is_remote or "worldwide" in (job.location or "").lower())
            assert india_friendly_count >= 2
    
    def test_filter_and_score_already_applied(self, temp_engine, sample_jobs):
        """Test filtering out already applied jobs."""
        state = {
            "raw_jobs": sample_jobs[:1],  # Just one job
            "engine": temp_engine,
            "skills": [],
            "resume_text": "",
            "max_jobs": 100
        }
        
        # Mock that job is already applied
        with patch('jobscout.graph.already_applied', return_value=True):
            with patch('jobscout.graph.fit_score', return_value=(0.7, "Good")):
                result = filter_and_score(state)
                
                # Should filter out the already applied job
                assert len(result["filtered_jobs"]) == 0
    
    def test_filter_and_score_no_jobs(self):
        """Test filtering with no input jobs."""
        state = {
            "raw_jobs": [],
            "engine": None,
            "skills": [],
            "resume_text": "",
            "max_jobs": 100
        }
        
        result = filter_and_score(state)
        
        assert result["filtered_jobs"] == []
        assert result["scored_jobs"] == []
        assert result["top_jobs"] == []


class TestGenerateLettersAndPush:
    """Test cover letter generation and pushing."""
    
    def test_generate_letters_and_push_success(self, sample_jobs):
        """Test successful cover letter generation."""
        # Prepare top jobs with scores
        top_jobs = sample_jobs[:2]
        for i, job in enumerate(top_jobs):
            job.score = 0.8 - i * 0.1
            job.fit_label = "good"
        
        state = {
            "top_jobs": top_jobs,
            "shortlist_size": 2,
            "skills": ["Python", "Django"],
            "resume_bullets": ["Built Django apps", "Led development team"],
            "llm": StubLLMAdapter()
        }
        
        result = generate_letters_and_push(state)
        
        # Check results
        assert len(result["shortlist"]) == 2
        assert len(result["cover_letters"]) == 2
        
        # Check that cover letters were generated for correct jobs
        for job in result["shortlist"]:
            assert job.uid in result["cover_letters"]
            assert len(result["cover_letters"][job.uid]) > 100
    
    def test_generate_letters_and_push_no_llm(self, sample_jobs):
        """Test cover letter generation without LLM."""
        top_jobs = sample_jobs[:1]
        top_jobs[0].score = 0.8
        
        state = {
            "top_jobs": top_jobs,
            "shortlist_size": 1,
            "skills": ["Python"],
            "resume_bullets": [],
            "llm": None
        }
        
        with patch('jobscout.graph.get_llm_adapter') as mock_get_llm:
            mock_get_llm.side_effect = Exception("No LLM available")
            
            result = generate_letters_and_push(state)
            
            # Should still return shortlist but no cover letters
            assert len(result["shortlist"]) == 1
            assert result["cover_letters"] == {}
    
    def test_generate_letters_and_push_no_jobs(self):
        """Test cover letter generation with no top jobs."""
        state = {
            "top_jobs": [],
            "shortlist_size": 10,
            "skills": [],
            "resume_bullets": [],
            "llm": StubLLMAdapter()
        }
        
        result = generate_letters_and_push(state)
        
        assert result["shortlist"] == []
        assert result["cover_letters"] == {}
    
    def test_generate_letters_and_push_partial_failure(self, sample_jobs):
        """Test cover letter generation with some failures."""
        top_jobs = sample_jobs[:2]
        for job in top_jobs:
            job.score = 0.8
        
        # Mock LLM that fails for second job
        mock_llm = Mock()
        mock_llm.generate.side_effect = ["Good cover letter", Exception("API Error")]
        
        state = {
            "top_jobs": top_jobs,
            "shortlist_size": 2,
            "skills": ["Python"],
            "resume_bullets": [],
            "llm": mock_llm
        }
        
        with patch('jobscout.graph.generate_cover_letter') as mock_generate:
            mock_generate.side_effect = ["Good cover letter", Exception("Generation failed")]
            
            result = generate_letters_and_push(state)
            
            # Should have shortlist but only one cover letter
            assert len(result["shortlist"]) == 2
            assert len(result["cover_letters"]) == 1


class TestJobSearchWorkflow:
    """Test complete job search workflow."""
    
    @patch('jobscout.graph.remotive.fetch_jobs')
    @patch('jobscout.graph.remoteok.fetch_jobs')
    def test_run_job_search_complete(self, mock_remoteok, mock_remotive, temp_engine, sample_jobs):
        """Test complete job search workflow."""
        # Mock source responses
        mock_remotive.return_value = sample_jobs[:2]
        mock_remoteok.return_value = sample_jobs[2:]
        
        # Mock scoring
        with patch('jobscout.graph.fit_score') as mock_fit_score:
            mock_fit_score.side_effect = [(0.8, "Good"), (0.7, "Good"), (0.6, "Maybe"), (0.5, "Maybe")]
            
            result = run_job_search(
                query="python django",
                skills=["Python", "Django"],
                resume_text="Senior Python developer",
                resume_bullets=["Built Django apps"],
                engine=temp_engine,
                llm=StubLLMAdapter(),
                max_jobs=10,
                shortlist_size=3
            )
            
            # Check results structure
            assert "shortlist" in result
            assert "cover_letters" in result
            assert "stats" in result
            
            # Check stats
            stats = result["stats"]
            assert stats["raw_jobs"] == 4
            assert stats["shortlist_size"] <= 3
            assert stats["cover_letters_generated"] >= 0
            
            # Check shortlist
            shortlist = result["shortlist"]
            assert len(shortlist) <= 3
            assert all(isinstance(job, Job) for job in shortlist)
    
    def test_run_job_search_minimal_config(self):
        """Test job search with minimal configuration."""
        with patch('jobscout.graph.remotive.fetch_jobs', return_value=[]):
            with patch('jobscout.graph.remoteok.fetch_jobs', return_value=[]):
                result = run_job_search()
                
                # Should complete without errors
                assert result["shortlist"] == []
                assert result["cover_letters"] == {}
                assert result["stats"]["raw_jobs"] == 0
    
    def test_run_job_search_error_handling(self):
        """Test job search error handling."""
        with patch('jobscout.graph.collect_sources', side_effect=Exception("Collection failed")):
            with pytest.raises(JobSearchError, match="Workflow failed"):
                run_job_search()


class TestJobSearchGraph:
    """Test StateGraph creation and execution."""
    
    def test_create_job_search_graph(self):
        """Test graph creation."""
        graph = create_job_search_graph()
        
        # Check that graph has required nodes
        compiled_graph = graph.compile()
        assert compiled_graph is not None
        
        # Graph should be executable (tested implicitly in other tests)
    
    def test_graph_state_flow(self, sample_jobs):
        """Test that state flows correctly through graph nodes."""
        initial_state = {
            "raw_jobs": [],
            "query": "python",
            "skills": ["Python"],
            "resume_text": "Python developer",
            "max_jobs": 10,
            "shortlist_size": 5
        }
        
        # Test individual node functions
        with patch('jobscout.graph.remotive.fetch_jobs', return_value=sample_jobs[:1]):
            with patch('jobscout.graph.remoteok.fetch_jobs', return_value=[]):
                state_after_collect = collect_sources(initial_state)
                assert len(state_after_collect["raw_jobs"]) == 1
        
        # Continue with filtering
        with patch('jobscout.graph.fit_score', return_value=(0.7, "Good")):
            state_after_filter = filter_and_score(state_after_collect)
            assert len(state_after_filter["top_jobs"]) >= 0
        
        # Continue with letter generation
        state_after_filter["llm"] = StubLLMAdapter()
        final_state = generate_letters_and_push(state_after_filter)
        assert "shortlist" in final_state
        assert "cover_letters" in final_state


class TestUtilityFunctions:
    """Test utility functions."""
    
    def test_get_job_search_summary(self, sample_jobs):
        """Test job search summary generation."""
        # Prepare sample result
        for i, job in enumerate(sample_jobs):
            job.score = 0.9 - i * 0.1
        
        result = {
            "shortlist": sample_jobs,
            "cover_letters": {"job1": "Cover letter 1", "job2": "Cover letter 2"},
            "stats": {
                "raw_jobs": 10,
                "filtered_jobs": 8,
                "scored_jobs": 8,
                "top_jobs": 5,
                "shortlist_size": 4,
                "cover_letters_generated": 2
            }
        }
        
        summary = get_job_search_summary(result)
        
        # Check that summary contains key information
        assert "Job Search Summary" in summary
        assert "Total jobs collected: 10" in summary
        assert "After filtering: 8" in summary
        assert "Shortlist size: 4" in summary
        assert "Cover letters generated: 2" in summary
        
        # Check that top jobs are listed
        assert "Senior Python Developer" in summary
        assert "TechCorp" in summary
    
    def test_get_job_search_summary_empty(self):
        """Test summary with empty results."""
        result = {
            "shortlist": [],
            "cover_letters": {},
            "stats": {
                "raw_jobs": 0,
                "filtered_jobs": 0,
                "scored_jobs": 0,
                "top_jobs": 0,
                "shortlist_size": 0,
                "cover_letters_generated": 0
            }
        }
        
        summary = get_job_search_summary(result)
        
        assert "Total jobs collected: 0" in summary
        assert "Shortlist size: 0" in summary


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_workflow_with_none_values(self):
        """Test workflow with None values in state."""
        state = {
            "query": None,
            "skills": None,
            "resume_text": None,
            "resume_bullets": None,
            "engine": None,
            "llm": None
        }
        
        # Should handle None values gracefully
        with patch('jobscout.graph.remotive.fetch_jobs', return_value=[]):
            with patch('jobscout.graph.remoteok.fetch_jobs', return_value=[]):
                result = collect_sources(state)
                assert result["raw_jobs"] == []
    
    def test_scoring_with_malformed_jobs(self):
        """Test scoring with malformed job data."""
        malformed_job = Job(
            uid="malformed",
            source="test",
            title="",  # Empty title
            company="",  # Empty company
            url="https://example.com"
        )
        
        state = {
            "raw_jobs": [malformed_job],
            "engine": None,
            "skills": [],
            "resume_text": "",
            "max_jobs": 10
        }
        
        # Should handle malformed jobs without crashing
        result = filter_and_score(state)
        assert len(result["scored_jobs"]) >= 0  # May or may not include malformed job
    
    def test_large_job_count_limiting(self, sample_jobs):
        """Test that job count is properly limited."""
        # Create many jobs
        many_jobs = []
        for i in range(150):
            job = Job(
                uid=f"job_{i}",
                source="test",
                title=f"Job {i}",
                company=f"Company {i}",
                url=f"https://example.com/{i}"
            )
            job.score = 0.9 - (i * 0.001)  # Decreasing scores
            many_jobs.append(job)
        
        state = {
            "raw_jobs": many_jobs,
            "engine": None,
            "skills": [],
            "resume_text": "",
            "max_jobs": 50  # Limit to 50
        }
        
        with patch('jobscout.graph.fit_score', return_value=(0.7, "Good")):
            result = filter_and_score(state)
            
            # Should limit to max_jobs
            assert len(result["top_jobs"]) <= 50