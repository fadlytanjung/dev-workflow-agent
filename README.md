# DevFlow AI

> **Autonomous Development Workflow Assistant**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Poetry](https://img.shields.io/badge/Poetry-1.8+-blue.svg)](https://python-poetry.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-green.svg)](https://github.com/langchain-ai/langgraph)
[![Anthropic](https://img.shields.io/badge/Anthropic-Claude%203.5-purple.svg)](https://www.anthropic.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A **multi-agent system architecture** for automating GitHub workflows using [Anthropic's Agent Skills pattern](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills). Built with LangGraph for orchestration and designed for real-world development automation.

> **📌 Project Status:** This repository contains comprehensive architectural documentation and implementation patterns for building a production-grade multi-agent system. The codebase is currently in active development. This README serves as both documentation and a blueprint for implementation.

---

## 📋 Table of Contents

- [Project Overview](#1-project-overview)
- [Architecture Design](#2-architecture-design)
- [Agent Skills Pattern](#3-agent-skills-pattern)
- [Project Structure](#4-project-structure)
- [Setup Guide](#5-setup-guide)
- [Multi-Agent Implementation](#6-multi-agent-implementation)
- [API Documentation](#7-api-documentation)
- [Workflow Examples](#8-workflow-examples)
- [Implementation Roadmap](#9-implementation-roadmap)



---

## 1. Project Overview

### 1.1 What is DevFlow AI?

DevFlow AI is an intelligent development assistant that automates critical GitHub workflows through **coordinated multi-agent collaboration**. It focuses on practical, high-value automations that developers actually need.

### 1.2 Core Capabilities

#### ✅ What It Does

| Capability | Description |
|------------|-------------|
| **Issue Analysis & PR Creation** | Scans GitHub issues, analyzes codebase context, creates branches, implements fixes, and generates pull requests with proper descriptions |
| **Automated Code Review** | Reviews PRs for code quality, checks for security vulnerabilities, suggests improvements, validates coding standards |
| **Documentation Maintenance** | Detects outdated documentation, updates README files, generates API documentation, maintains CHANGELOG |
| **Intelligent Testing** | Language-agnostic test generation, focuses on unit tests, calculates code coverage, supports Python/JavaScript/Java/Go |
| **Smart Notifications** | Slack integration for team updates, Telegram for personal notifications, Email brainstorming tool |

#### ❌ What It Doesn't Do (Simplified Scope)

- ❌ Complex integration tests
- ❌ Full CI/CD pipeline management
- ❌ Infrastructure provisioning
- ❌ Database migrations

### 1.3 Key Architectural Features

| Feature | Description |
|---------|-------------|
| **Skill-Based Agents** | Implements Anthropic's Agent Skills pattern (Oct 2024) with progressive disclosure |
| **Real GitHub Integration** | Designed to create PRs, manage issues, and interact with repositories |
| **Multi-Language Support** | Architecture supports test generation across Python/JS/Java/Go |
| **Production-Ready Design** | Includes patterns for PostgreSQL persistence, proper error handling, and observability |
| **Tool-Heavy Architecture** | Designed with 25+ tools across 5 specialized agents |
| **Observable** | Integration points for LangSmith tracing and monitoring |



---

## 2. Architecture Design

### 2.1 Multi-Agent System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR (LangGraph)                      │
│                                                                  │
│   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐        │
│   │   Router    │───▶│   Planner   │───▶│  Executor   │        │
│   │   Node      │    │    Node     │    │    Node     │        │
│   └─────────────┘    └─────────────┘    └─────────────┘        │
│                                                                  │
└────────────────────────────┬────────────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│ GitHub Agent  │    │ Review Agent  │    │  Test Agent   │
│   (Subgraph)  │    │  (Subgraph)   │    │  (Subgraph)   │
│               │    │               │    │               │
│ ┌───────────┐ │    │ ┌───────────┐ │    │ ┌───────────┐ │
│ │  Skills/  │ │    │ │  Skills/  │ │    │ │  Skills/  │ │
│ │ SKILL.md  │ │    │ │ SKILL.md  │ │    │ │ SKILL.md  │ │
│ └───────────┘ │    │ └───────────┘ │    │ └───────────┘ │
│ ┌───────────┐ │    │ ┌───────────┐ │    │ ┌───────────┐ │
│ │   Tools   │ │    │ │   Tools   │ │    │ │   Tools   │ │
│ └───────────┘ │    │ └───────────┘ │    │ └───────────┘ │
└───────────────┘    └───────────────┘    └───────────────┘
        │                    │                    │
        └────────────────────┼────────────────────┘
                             │
                    ┌────────▼────────┐
                    │   Shared State   │
                    │   (PostgreSQL)   │
                    └─────────────────┘
```

### 2.2 Agent Overview

| Agent | Purpose | Tools | Skills |
|-------|---------|-------|--------|
| **Orchestrator** | Routes tasks, coordinates agents | - | Planning, Routing, Synthesis |
| **GitHub Agent** | Repository operations | 15 | Issue/PR management, Code retrieval |
| **Code Review Agent** | Quality analysis | 8 | Security, Best practices, Complexity |
| **Test Agent** | Test generation & execution | 12 | Multi-language testing, Coverage |
| **Docs Agent** | Documentation maintenance | 7 | README, API docs, Changelog |
| **Comms Agent** | Notifications | 6 | Slack, Telegram, Email |

### 2.3 LangGraph State Design

```python
from typing import TypedDict, Annotated, Literal, Optional, List, Dict, Any
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage

class DevFlowState(TypedDict):
    """Shared state across all agents"""
    
    # Conversation history
    messages: Annotated[List[BaseMessage], add_messages]
    
    # Workflow metadata
    workflow_id: str
    workflow_type: Literal[
        "fix_issue", 
        "review_pr", 
        "update_docs", 
        "generate_tests",
        "brainstorm_email"
    ]
    
    # GitHub context
    repo_owner: str
    repo_name: str
    issue_number: Optional[int]
    pr_number: Optional[int]
    branch_name: Optional[str]
    
    # Agent outputs
    github_data: Dict[str, Any]  # Issue/PR data, file contents
    review_results: Dict[str, Any]  # Code review findings
    test_results: Dict[str, Any]  # Generated tests, coverage
    doc_updates: Dict[str, Any]  # Documentation changes
    
    # Communication
    notifications: List[Dict[str, str]]
    
    # Routing
    next_agent: Optional[str]
    requires_human_approval: bool
    
    # Error handling
    errors: List[Dict[str, str]]
    retry_count: int
    
    # Completion
    final_result: Optional[Dict[str, Any]]
```

### 2.4 Workflow Graphs

#### Workflow 1: Fix Issue → Create PR

```mermaid
graph TD
    A[User: Fix issue #42] --> B[Orchestrator Agent]
    B --> C{Analyze Task}
    C -->|Skill: repository_navigation| D[GitHub Agent: Fetch Issue]
    D --> E[GitHub Agent: Search Related Code]
    E --> F[GitHub Agent: Get File Contents]
    F --> G{Issue Analysis Complete?}
    G -->|Yes| H[Code Review Agent: Analyze Context]
    H --> I[Code Review Agent: Suggest Fix]
    I --> J{Human Approval?}
    J -->|Yes| K[GitHub Agent: Create Branch]
    K --> L[GitHub Agent: Commit Changes]
    L --> M[Test Agent: Generate Tests]
    M --> N[Test Agent: Run Tests]
    N --> O{Tests Pass?}
    O -->|Yes| P[GitHub Agent: Create PR]
    O -->|No| Q[Code Review Agent: Fix Issues]
    Q --> N
    P --> R[Docs Agent: Check if Docs Needed]
    R --> S[Docs Agent: Update README]
    S --> T[Comms Agent: Notify Slack]
    T --> U[Comms Agent: Send Telegram Alert]
    U --> V[Return PR URL]
```

#### Workflow 2: Code Review PR

```mermaid
graph TD
    A[User: Review PR #123] --> B[Orchestrator Agent]
    B --> C[GitHub Agent: Fetch PR Details]
    C --> D[GitHub Agent: Get Diff]
    D --> E[Code Review Agent: Analyze Changes]
    E --> F[Code Review Agent: Security Check]
    F --> G[Code Review Agent: Best Practices]
    G --> H[Test Agent: Check Test Coverage]
    H --> I[Docs Agent: Verify Doc Updates]
    I --> J{Issues Found?}
    J -->|Yes| K[GitHub Agent: Add Review Comments]
    J -->|No| L[GitHub Agent: Approve PR]
    K --> M[Comms Agent: Notify Author]
    L --> M
    M --> N[Return Review Summary]
```


---

## 3. Agent Skills Pattern

### 3.1 Understanding Anthropic's Agent Skills

Based on [Anthropic's Agent Skills article](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills), Skills are **organized folders of instructions, scripts, and resources** that agents can discover and load dynamically.

> **Core Principle:** "Building a skill for an agent is like putting together an onboarding guide for a new hire."

### 3.2 The Problem: Context Stuffing vs. Progressive Disclosure

**Traditional Approach (God Agent):**
```
System Prompt (3,200 tokens):
- How to analyze issues
- How to review code
- How to write tests
- How to update docs
- How to handle errors
- How to format output
- Security guidelines
- Best practices
- Edge cases
- ...
```

**Agent Skills Approach (Progressive Disclosure):**
```
GitHub Agent receives:
- Base prompt (200 tokens)
- SKILL.md: "issue_analysis" (400 tokens)
- Tools: create_branch, get_file_content, create_pr

Test Agent receives:
- Base prompt (200 tokens)  
- SKILL.md: "pytest_generation" (350 tokens)
- Tools: run_pytest, calculate_coverage
```

**The Result:** Context is **smaller, focused, and relevant** - reducing hallucination and improving reliability.

### 3.3 Skill Anatomy: Progressive Disclosure

Skills use **progressive disclosure** - loading information only as needed:

```
Level 1: Metadata (name + description) → Always in system prompt
Level 2: SKILL.md body → Loaded when skill is triggered  
Level 3: Additional files → Loaded on demand
```

### 3.3 Skill Directory Structure

Each skill is a directory with a `SKILL.md` file:

```
skills/
├── github/
│   ├── SKILL.md              # Main skill definition
│   ├── issues.md             # Issue management details
│   ├── pull_requests.md      # PR workflow details
│   └── scripts/
│       ├── create_branch.py
│       └── commit_files.py
│
├── code_review/
│   ├── SKILL.md
│   ├── security_patterns.md
│   ├── best_practices.md
│   └── scripts/
│       ├── analyze_code.py
│       └── run_linter.py
│
├── testing/
│   ├── SKILL.md
│   ├── python_testing.md
│   ├── javascript_testing.md
│   └── scripts/
│       ├── generate_tests.py
│       └── run_coverage.py
│
└── documentation/
    ├── SKILL.md
    ├── api_docs.md
    └── scripts/
        └── generate_docs.py
```

### 3.4 SKILL.md Format

Each `SKILL.md` starts with YAML frontmatter:

```markdown
---
name: GitHub Operations
description: Manages GitHub repositories, issues, PRs, and branches
tools:
  - github_api
  - git_cli
triggers:
  - "create PR"
  - "fix issue"
  - "commit changes"
---

# GitHub Operations Skill

This skill enables repository management operations.

## When to Use
- Creating or updating pull requests
- Managing issues and labels
- Branch operations
- Code commits

## Available Operations

### Issue Management
See [issues.md](./issues.md) for detailed workflows.

### Pull Request Workflow  
See [pull_requests.md](./pull_requests.md) for PR operations.

## Scripts
- `scripts/create_branch.py` - Create feature branches
- `scripts/commit_files.py` - Commit with proper messages
```

### 3.5 Skill Loading Flow

```
┌─────────────────────────────────────────────────────────┐
│                    Agent Startup                         │
│  Load all skill metadata (name + description) into      │
│  system prompt                                           │
└─────────────────────────┬───────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                   User Request                           │
│  "Fix issue #42 in the auth module"                     │
└─────────────────────────┬───────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│              Skill Selection (by Claude)                 │
│  Based on metadata, select: github, code_review         │
└─────────────────────────┬───────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│              Load SKILL.md Content                       │
│  Read full github/SKILL.md into context                 │
└─────────────────────────┬───────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│           Load Additional Files (as needed)              │
│  Read issues.md, execute scripts/create_branch.py       │
└─────────────────────────────────────────────────────────┘
```

---

## 4. Project Structure

### 4.1 Complete Directory Layout

```
devflow-ai/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── release.yml
│
├── skills/                          # Agent Skills (SKILL.md pattern)
│   ├── github/
│   │   ├── SKILL.md
│   │   ├── issues.md
│   │   ├── pull_requests.md
│   │   └── scripts/
│   │       ├── create_branch.py
│   │       └── commit_files.py
│   │
│   ├── code_review/
│   │   ├── SKILL.md
│   │   ├── security_patterns.md
│   │   └── scripts/
│   │       └── analyze_code.py
│   │
│   ├── testing/
│   │   ├── SKILL.md
│   │   ├── python_testing.md
│   │   ├── javascript_testing.md
│   │   └── scripts/
│   │       └── generate_tests.py
│   │
│   ├── documentation/
│   │   ├── SKILL.md
│   │   └── scripts/
│   │       └── generate_docs.py
│   │
│   └── communications/
│       ├── SKILL.md
│       └── scripts/
│           └── send_notification.py
│
├── src/
│   ├── __init__.py
│   │
│   ├── agents/                      # Agent implementations
│   │   ├── __init__.py
│   │   ├── base.py                  # BaseAgent class
│   │   │
│   │   ├── orchestrator/            # Orchestrator agent
│   │   │   ├── __init__.py
│   │   │   ├── agent.py
│   │   │   ├── graph.py             # LangGraph definition
│   │   │   └── nodes.py             # Graph nodes
│   │   │
│   │   ├── github/                  # GitHub agent
│   │   │   ├── __init__.py
│   │   │   ├── agent.py
│   │   │   ├── graph.py
│   │   │   ├── nodes.py
│   │   │   └── tools.py             # Tool definitions
│   │   │
│   │   ├── code_review/             # Code review agent
│   │   │   ├── __init__.py
│   │   │   ├── agent.py
│   │   │   ├── graph.py
│   │   │   ├── nodes.py
│   │   │   └── tools.py
│   │   │
│   │   ├── testing/                 # Test agent
│   │   │   ├── __init__.py
│   │   │   ├── agent.py
│   │   │   ├── graph.py
│   │   │   ├── nodes.py
│   │   │   └── tools.py
│   │   │
│   │   ├── documentation/           # Docs agent
│   │   │   ├── __init__.py
│   │   │   ├── agent.py
│   │   │   ├── graph.py
│   │   │   ├── nodes.py
│   │   │   └── tools.py
│   │   │
│   │   └── communications/          # Comms agent
│   │       ├── __init__.py
│   │       ├── agent.py
│   │       ├── graph.py
│   │       ├── nodes.py
│   │       └── tools.py
│   │
│   ├── core/                        # Core functionality
│   │   ├── __init__.py
│   │   ├── state.py                 # Shared state definitions
│   │   ├── config.py                # Configuration management
│   │   ├── skills_loader.py         # Load SKILL.md files
│   │   └── errors.py                # Custom exceptions
│   │
│   ├── workflows/                   # Workflow definitions
│   │   ├── __init__.py
│   │   ├── fix_issue.py
│   │   ├── review_pr.py
│   │   ├── generate_tests.py
│   │   └── update_docs.py
│   │
│   ├── integrations/                # External integrations
│   │   ├── __init__.py
│   │   ├── github_client.py
│   │   ├── slack_client.py
│   │   ├── telegram_client.py
│   │   └── smtp_client.py
│   │
│   ├── persistence/                 # Database layer
│   │   ├── __init__.py
│   │   ├── models.py
│   │   ├── database.py
│   │   └── repositories.py
│   │
│   ├── api/                         # FastAPI application
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   ├── workflows.py
│   │   │   └── health.py
│   │   ├── schemas.py
│   │   └── dependencies.py
│   │
│   └── cli/                         # CLI interface
│       ├── __init__.py
│       └── main.py
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_agents/
│   │   ├── test_tools/
│   │   └── test_workflows/
│   └── integration/
│       └── test_api.py
│
├── docs/
│   ├── getting-started.md
│   ├── architecture.md
│   ├── agents/
│   │   ├── github.md
│   │   ├── code-review.md
│   │   └── testing.md
│   └── api-reference.md
│
├── scripts/
│   ├── setup_db.py
│   └── seed_data.py
│
├── .env.example
├── .gitignore
├── .python-version                  # Python version for pyenv
├── Makefile                         # Development commands
├── pyproject.toml                   # Poetry configuration
├── poetry.lock
├── README.md
└── LICENSE
```

### 4.2 Makefile

```makefile
.PHONY: install dev test lint format clean run

# Install dependencies
install:
	poetry install

# Install with dev dependencies
dev:
	poetry install --with dev

# Run tests
test:
	poetry run pytest tests/ -v --cov=src

# Run linter
lint:
	poetry run ruff check src/ tests/
	poetry run mypy src/

# Format code
format:
	poetry run ruff format src/ tests/
	poetry run isort src/ tests/

# Clean cache files
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .mypy_cache -exec rm -rf {} +
	rm -rf .coverage htmlcov/

# Run API server
run:
	poetry run uvicorn src.api.main:app --reload --port 8000

# Run with LangGraph Studio
studio:
	poetry run langgraph dev

# Setup database
db-setup:
	poetry run python scripts/setup_db.py

# Run migrations
db-migrate:
	poetry run alembic upgrade head
```

### 4.3 pyproject.toml

```toml
[tool.poetry]
name = "devflow-ai"
version = "0.1.0"
description = "Autonomous Development Workflow Assistant using Multi-Agent AI"
authors = ["Your Name <your.email@example.com>"]
readme = "README.md"
packages = [{include = "src"}]

[tool.poetry.dependencies]
python = "^3.11"

# Core Framework
langgraph = "^0.2.0"
langchain = "^0.3.0"
langchain-anthropic = "^0.2.0"
langsmith = "^0.1.0"

# API
fastapi = "^0.115.0"
uvicorn = {extras = ["standard"], version = "^0.30.0"}
pydantic = "^2.9.0"
sse-starlette = "^2.1.0"

# Database
sqlalchemy = "^2.0.0"
asyncpg = "^0.29.0"
alembic = "^1.13.0"

# GitHub Integration
PyGithub = "^2.4.0"

# Communications
requests = "^2.32.0"
python-telegram-bot = "^21.5.0"

# Utilities
python-dotenv = "^1.0.0"
click = "^8.1.0"
rich = "^13.8.0"
tenacity = "^9.0.0"
pyyaml = "^6.0.0"

[tool.poetry.group.dev.dependencies]
pytest = "^8.3.0"
pytest-cov = "^5.0.0"
pytest-asyncio = "^0.24.0"
ruff = "^0.6.0"
mypy = "^1.11.0"
isort = "^5.13.0"

[tool.poetry.scripts]
devflow = "src.cli.main:cli"

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "N", "W"]

[tool.mypy]
python_version = "3.11"
strict = true

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]

[build-system]
requires = ["poetry-core"]
build-backend = "poetry.core.masonry.api"
```

### 4.4 Environment Configuration

```bash
# .env.example

# ========================================
# DevFlow AI Configuration
# ========================================

# Anthropic API
ANTHROPIC_API_KEY=sk-ant-xxxxx

# LangSmith (Optional - for tracing)
LANGSMITH_API_KEY=lsv2_xxxxx
LANGSMITH_PROJECT=devflow-ai
LANGSMITH_TRACING=true

# Database
DATABASE_URL=postgresql://postgres:password@localhost:5432/devflow_ai

# GitHub Integration
GITHUB_TOKEN=ghp_xxxxx

# Slack Integration
SLACK_BOT_TOKEN=xoxb-xxxxx
SLACK_CHANNEL_ID=C01234567

# Telegram Integration
TELEGRAM_BOT_TOKEN=1234567890:ABCdefGHI...
TELEGRAM_CHAT_ID=123456789

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
```

---

## 5. Setup Guide

### 5.1 Prerequisites

Before implementing this architecture, ensure you have:

- **Python 3.11+** - Required for modern type hints and performance
- **Poetry 1.8+** - Dependency management
- **PostgreSQL 14+** - For production state persistence (SQLite for development)
- **GitHub Personal Access Token** - For GitHub API access
- **Anthropic API Key** - For Claude API access
- **Basic Understanding of:**
  - LangGraph and state machines
  - Pydantic for data validation
  - Async Python programming

### 5.2 Quick Start

> **Note:** This is the intended setup flow. Implementation of individual components is in progress.

```bash
# Clone repository
git clone https://github.com/fadlytanjung/dev-workflow-agent.git
cd dev-workflow-agent

# Install Poetry (if not installed)
curl -sSL https://install.python-poetry.org | python3 -

# Install dependencies (when available)
make install

# Copy environment template
cp .env.example .env

# Edit .env with your API keys
# ANTHROPIC_API_KEY=your_key_here
# GITHUB_TOKEN=your_token_here
# DATABASE_URL=postgresql://user:pass@localhost/devflow

# Run tests
make test

# Start development server
make run
```

### 5.3 Development Workflow

```bash
# Format code
make format

# Run linter
make lint

# Run tests with coverage
make test

# Clean cache files
make clean

# Run with LangGraph Studio (for debugging)
make studio
```

### 5.4 Implementation Checklist

When implementing this architecture, follow this order:

- [ ] **Core Infrastructure**
  - [ ] Set up project structure
  - [ ] Configure Poetry dependencies
  - [ ] Set up database models
  - [ ] Create base configuration

- [ ] **Skills System**
  - [ ] Implement SKILL.md parser
  - [ ] Create skill loader
  - [ ] Build progressive disclosure logic

- [ ] **Base Agent**
  - [ ] Implement BaseAgent class
  - [ ] Add tool registration system
  - [ ] Create agent factory

- [ ] **Individual Agents**
  - [ ] GitHub Agent (tools + graph)
  - [ ] Code Review Agent (tools + graph)
  - [ ] Test Agent (tools + graph)
  - [ ] Docs Agent (tools + graph)
  - [ ] Comms Agent (tools + graph)

- [ ] **Orchestrator**
  - [ ] Build orchestrator graph
  - [ ] Implement routing logic
  - [ ] Add state management

- [ ] **API & CLI**
  - [ ] FastAPI endpoints
  - [ ] CLI interface
  - [ ] Authentication

- [ ] **Testing & Observability**
  - [ ] Unit tests
  - [ ] Integration tests
  - [ ] LangSmith integration

---

## 6. Multi-Agent Implementation

### 6.1 Tool Definition Pattern

Tools are defined using `@tool` decorator with Pydantic schemas:

```python
# src/agents/github/tools.py

from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import Optional, List
from github import Github

# Initialize client (injected via dependency)
gh: Github = None

def init_github(token: str):
    global gh
    gh = Github(token)

# --- Tool Input Schemas ---

class GetIssueInput(BaseModel):
    """Input for get_issue tool."""
    repo_owner: str = Field(description="Repository owner/organization")
    repo_name: str = Field(description="Repository name")
    issue_number: int = Field(description="Issue number to fetch")

class SearchCodeInput(BaseModel):
    """Input for search_code tool."""
    repo_owner: str = Field(description="Repository owner")
    repo_name: str = Field(description="Repository name")
    query: str = Field(description="Search query")
    max_results: int = Field(default=10, description="Max results to return")

class CreateBranchInput(BaseModel):
    """Input for create_branch tool."""
    repo_owner: str = Field(description="Repository owner")
    repo_name: str = Field(description="Repository name")
    branch_name: str = Field(description="New branch name")
    from_branch: str = Field(default="main", description="Source branch")

class CreatePRInput(BaseModel):
    """Input for create_pull_request tool."""
    repo_owner: str = Field(description="Repository owner")
    repo_name: str = Field(description="Repository name")
    title: str = Field(description="PR title")
    body: str = Field(description="PR description")
    head_branch: str = Field(description="Source branch")
    base_branch: str = Field(default="main", description="Target branch")

# --- Tool Implementations ---

@tool(args_schema=GetIssueInput)
def get_issue(repo_owner: str, repo_name: str, issue_number: int) -> dict:
    """Fetch detailed information about a GitHub issue."""
    repo = gh.get_repo(f"{repo_owner}/{repo_name}")
    issue = repo.get_issue(issue_number)
    return {
        "number": issue.number,
        "title": issue.title,
        "body": issue.body,
        "state": issue.state,
        "labels": [l.name for l in issue.labels],
        "url": issue.html_url
    }

@tool(args_schema=SearchCodeInput)
def search_code(repo_owner: str, repo_name: str, query: str, max_results: int = 10) -> list:
    """Search for code in a repository."""
    results = gh.search_code(f"{query} repo:{repo_owner}/{repo_name}")
    return [{"path": r.path, "url": r.html_url} for r in results[:max_results]]

@tool(args_schema=CreateBranchInput)
def create_branch(repo_owner: str, repo_name: str, branch_name: str, from_branch: str = "main") -> dict:
    """Create a new branch in the repository."""
    repo = gh.get_repo(f"{repo_owner}/{repo_name}")
    source = repo.get_branch(from_branch)
    repo.create_git_ref(f"refs/heads/{branch_name}", source.commit.sha)
    return {"branch": branch_name, "sha": source.commit.sha, "success": True}

@tool(args_schema=CreatePRInput)
def create_pull_request(repo_owner: str, repo_name: str, title: str, body: str, 
                        head_branch: str, base_branch: str = "main") -> dict:
    """Create a pull request."""
    repo = gh.get_repo(f"{repo_owner}/{repo_name}")
    pr = repo.create_pull(title=title, body=body, head=head_branch, base=base_branch)
    return {"pr_number": pr.number, "url": pr.html_url, "success": True}

# --- Export all tools ---

def get_github_tools() -> list:
    """Return all GitHub agent tools."""
    return [get_issue, search_code, create_branch, create_pull_request]
```

### 6.2 Base Agent Pattern

```python
# src/agents/base.py

from abc import ABC, abstractmethod
from typing import List
from langchain_core.tools import BaseTool
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent

class BaseAgent(ABC):
    """Base class for all agents."""
    
    def __init__(self, skills_path: str):
        self.skills = self._load_skills(skills_path)
        self.llm = ChatAnthropic(model="claude-sonnet-4-20250514")
        self.tools = self.get_tools()
        self.agent = self._create_agent()
    
    def _load_skills(self, path: str) -> dict:
        """Load SKILL.md for system prompt."""
        # Parse SKILL.md frontmatter and body
        pass
    
    def _create_agent(self):
        """Create ReAct agent with tools."""
        return create_react_agent(
            self.llm,
            self.tools,
            state_modifier=self._get_system_prompt()
        )
    
    def _get_system_prompt(self) -> str:
        """Build system prompt from skills."""
        return f"""You are a specialized agent with these skills:
{self.skills.get('body', '')}

Use your tools to accomplish tasks. Be precise and thorough."""
    
    @abstractmethod
    def get_tools(self) -> List[BaseTool]:
        """Return list of tools for this agent."""
        pass
```

### 6.3 Agent Subgraph Structure

Each agent has its own graph with nodes:

```python
# src/agents/github/graph.py

from langgraph.graph import StateGraph, END
from src.core.state import AgentState

def build_github_graph() -> StateGraph:
    """Build GitHub agent subgraph."""
    
    graph = StateGraph(AgentState)
    
    # Add nodes
    graph.add_node("analyze", analyze_task_node)
    graph.add_node("execute", execute_tools_node)
    graph.add_node("validate", validate_result_node)
    
    # Add edges
    graph.add_edge("analyze", "execute")
    graph.add_conditional_edges(
        "execute",
        should_retry,
        {"retry": "execute", "done": "validate"}
    )
    graph.add_edge("validate", END)
    
    graph.set_entry_point("analyze")
    
    return graph.compile()
```

### 6.4 Orchestrator Multi-Agent Coordination

```python
# src/agents/orchestrator/graph.py

from langgraph.graph import StateGraph, END
from src.core.state import WorkflowState
from src.agents.github import GitHubAgent
from src.agents.code_review import CodeReviewAgent

def build_orchestrator_graph() -> StateGraph:
    """Build main orchestrator graph with agent subgraphs."""
    
    # Initialize agents
    github_agent = GitHubAgent("skills/github")
    review_agent = CodeReviewAgent("skills/code_review")
    
    graph = StateGraph(WorkflowState)
    
    # Add nodes
    graph.add_node("planner", planner_node)
    graph.add_node("router", router_node)
    graph.add_node("github_agent", github_agent.agent)
    graph.add_node("review_agent", review_agent.agent)
    graph.add_node("synthesize", synthesize_node)
    
    # Router decides which agent to invoke
    graph.add_conditional_edges(
        "router",
        route_to_agent,
        {
            "github": "github_agent",
            "review": "review_agent",
            "done": "synthesize"
        }
    )
    
    # Agents return to router
    graph.add_edge("github_agent", "router")
    graph.add_edge("review_agent", "router")
    graph.add_edge("synthesize", END)
    
    graph.set_entry_point("planner")
    graph.add_edge("planner", "router")
    
    return graph.compile()

# --- Node Implementations ---

def planner_node(state: WorkflowState) -> dict:
    """Plan the workflow steps."""
    # Use LLM to create execution plan
    return {"plan": [...], "current_step": 0}

def router_node(state: WorkflowState) -> dict:
    """Route to appropriate agent based on current step."""
    # Determine next agent from plan
    return {"current_agent": "github"}

def route_to_agent(state: WorkflowState) -> str:
    """Conditional edge function."""
    if state.get("completed"):
        return "done"
    return state.get("current_agent", "github")

def synthesize_node(state: WorkflowState) -> dict:
    """Combine results from all agents."""
    return {"final_result": {...}}
```

### 6.5 Shared State Definition

```python
# src/core/state.py

from typing import TypedDict, Annotated, Optional, List, Dict, Any
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage

class WorkflowState(TypedDict):
    """Shared state across orchestrator and agents."""
    
    # Messages
    messages: Annotated[List[BaseMessage], add_messages]
    
    # Workflow context
    workflow_id: str
    workflow_type: str
    current_agent: Optional[str]
    
    # GitHub context
    repo_owner: str
    repo_name: str
    issue_number: Optional[int]
    pr_number: Optional[int]
    
    # Agent results (each agent writes to its key)
    github_result: Optional[Dict[str, Any]]
    review_result: Optional[Dict[str, Any]]
    test_result: Optional[Dict[str, Any]]
    docs_result: Optional[Dict[str, Any]]
    
    # Control flow
    next_action: Optional[str]
    completed_steps: List[str]
    errors: List[str]

class AgentState(TypedDict):
    """State for individual agent subgraphs."""
    
    messages: Annotated[List[BaseMessage], add_messages]
    task: str
    context: Dict[str, Any]
    result: Optional[Dict[str, Any]]
    tool_calls: List[Dict[str, Any]]
```

### 6.6 Skills Loader

```python
# src/core/skills_loader.py

import yaml
from pathlib import Path
from typing import Dict, Any

def load_skill(skill_path: Path) -> Dict[str, Any]:
    """Load a skill from SKILL.md file."""
    
    skill_file = skill_path / "SKILL.md"
    content = skill_file.read_text()
    
    # Parse YAML frontmatter
    if content.startswith("---"):
        _, frontmatter, body = content.split("---", 2)
        metadata = yaml.safe_load(frontmatter)
    else:
        metadata = {}
        body = content
    
    return {
        "name": metadata.get("name", skill_path.name),
        "description": metadata.get("description", ""),
        "triggers": metadata.get("triggers", []),
        "tools": metadata.get("tools", []),
        "body": body.strip(),
        "path": skill_path
    }

def load_all_skills(skills_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load all skills from skills directory."""
    
    skills = {}
    for skill_path in skills_dir.iterdir():
        if skill_path.is_dir() and (skill_path / "SKILL.md").exists():
            skills[skill_path.name] = load_skill(skill_path)
    
    return skills

def build_skills_prompt(skills: Dict[str, Dict[str, Any]]) -> str:
    """Build system prompt section with skill metadata."""
    
    lines = ["Available Skills:"]
    for name, skill in skills.items():
        lines.append(f"- **{skill['name']}**: {skill['description']}")
    
    return "\n".join(lines)
```

### 6.7 Additional Tool Examples

#### Code Review Agent Tools

```python
# src/agents/code_review/tools.py

from langchain_core.tools import tool
from pydantic import BaseModel, Field
import ast
import re

class AnalyzeCodeInput(BaseModel):
    code: str = Field(description="Source code to analyze")
    language: str = Field(description="Programming language (python, javascript, etc.)")

class SecurityCheckInput(BaseModel):
    code: str = Field(description="Source code to check")

@tool(args_schema=AnalyzeCodeInput)
def analyze_code_structure(code: str, language: str) -> dict:
    """Analyze code structure and complexity."""
    if language == "python":
        tree = ast.parse(code)
        functions = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        return {"functions": functions, "classes": classes, "loc": len(code.splitlines())}
    return {"error": f"Language {language} not supported"}

@tool(args_schema=SecurityCheckInput)
def check_security_patterns(code: str) -> list:
    """Check for common security vulnerabilities."""
    issues = []
    patterns = {
        "SQL Injection": r"execute\s*\([^)]*%s",
        "Hardcoded Secret": r"(password|api_key|secret)\s*=\s*['\"][^'\"]+['\"]",
    }
    for issue_type, pattern in patterns.items():
        if re.search(pattern, code, re.IGNORECASE):
            issues.append({"type": issue_type, "severity": "high"})
    return issues

def get_review_tools() -> list:
    return [analyze_code_structure, check_security_patterns]
```

#### Test Agent Tools

```python
# src/agents/testing/tools.py

from langchain_core.tools import tool
from pydantic import BaseModel, Field
import subprocess

class GenerateTestInput(BaseModel):
    code: str = Field(description="Source code to generate tests for")
    language: str = Field(description="Programming language")
    framework: str = Field(default="pytest", description="Test framework")

class RunTestsInput(BaseModel):
    test_dir: str = Field(description="Directory containing tests")

@tool(args_schema=GenerateTestInput)
def generate_unit_tests(code: str, language: str, framework: str = "pytest") -> str:
    """Generate unit tests for the given code."""
    # This would use LLM to generate tests
    # Return generated test code as string
    return f"# Generated {framework} tests for {language}\n..."

@tool(args_schema=RunTestsInput)
def run_tests(test_dir: str) -> dict:
    """Execute tests and return results."""
    result = subprocess.run(
        ["pytest", test_dir, "-v", "--tb=short"],
        capture_output=True, text=True, timeout=60
    )
    return {
        "passed": result.returncode == 0,
        "output": result.stdout,
        "errors": result.stderr
    }

def get_test_tools() -> list:
    return [generate_unit_tests, run_tests]
```

#### Communications Agent Tools

```python
# src/agents/communications/tools.py

from langchain_core.tools import tool
from pydantic import BaseModel, Field
import requests

class SlackMessageInput(BaseModel):
    channel: str = Field(description="Slack channel ID")
    message: str = Field(description="Message to send")

class TelegramMessageInput(BaseModel):
    message: str = Field(description="Message to send")

@tool(args_schema=SlackMessageInput)
def send_slack_message(channel: str, message: str) -> dict:
    """Send a message to Slack channel."""
    import os
    response = requests.post(
        "https://slack.com/api/chat.postMessage",
        headers={"Authorization": f"Bearer {os.getenv('SLACK_BOT_TOKEN')}"},
        json={"channel": channel, "text": message}
    )
    return {"success": response.json().get("ok", False)}

@tool(args_schema=TelegramMessageInput)
def send_telegram_message(message: str) -> dict:
    """Send a message via Telegram bot."""
    import os
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    response = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": message}
    )
    return {"success": response.json().get("ok", False)}

def get_comms_tools() -> list:
    return [send_slack_message, send_telegram_message]
```

---

## 7. API Documentation

### 7.1 Endpoints Overview

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/workflow/invoke` | Execute workflow synchronously |
| `POST` | `/api/workflow/stream` | Execute workflow with SSE streaming |
| `GET` | `/api/workflow/{id}` | Get workflow status |
| `GET` | `/api/workflows` | List workflows |
| `POST` | `/api/workflow/{id}/cancel` | Cancel running workflow |

### 7.2 Invoke Workflow

```bash
curl -X POST http://localhost:8000/api/workflow/invoke \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "workflow_type": "fix_issue",
    "input": {
      "repo_owner": "username",
      "repo_name": "project",
      "issue_number": 42
    }
  }'
```

**Response:**

```json
{
  "workflow_id": "wf_abc123",
  "status": "completed",
  "result": {
    "pr_number": 123,
    "pr_url": "https://github.com/user/repo/pull/123"
  }
}
```

---

## 8. Workflow Examples

### 8.1 Fix Issue Workflow

```mermaid
graph TD
    A[Start] --> B[GitHub Agent: Fetch Issue]
    B --> C[GitHub Agent: Search Code]
    C --> D[Review Agent: Analyze]
    D --> E{Human Approval?}
    E -->|Yes| F[GitHub Agent: Create Branch]
    F --> G[GitHub Agent: Commit Fix]
    G --> H[Test Agent: Generate Tests]
    H --> I[Test Agent: Run Tests]
    I --> J{Tests Pass?}
    J -->|Yes| K[GitHub Agent: Create PR]
    J -->|No| L[Review Agent: Fix]
    L --> I
    K --> M[Comms Agent: Notify]
    M --> N[End]
```

### 8.2 Code Review Workflow

```mermaid
graph TD
    A[Start] --> B[GitHub Agent: Fetch PR]
    B --> C[Review Agent: Analyze Code]
    C --> D[Review Agent: Security Check]
    D --> E[Test Agent: Check Coverage]
    E --> F{Issues Found?}
    F -->|Yes| G[GitHub Agent: Add Comments]
    F -->|No| H[GitHub Agent: Approve]
    G --> I[Comms Agent: Notify Author]
    H --> I
    I --> J[End]
```

---

## 9. Implementation Roadmap

### Phase 1: Foundation (Week 1-2)

- [ ] Project setup with Poetry
- [ ] Base agent class implementation
- [ ] Skills loader (SKILL.md parser)
- [ ] LangGraph state definitions
- [ ] Database models

### Phase 2: Core Agents (Week 2-3)

- [ ] GitHub Agent with subgraph
- [ ] Code Review Agent
- [ ] Test Agent (Python/JS support)
- [ ] Documentation Agent
- [ ] Communications Agent

### Phase 3: Orchestration (Week 3-4)

- [ ] Orchestrator multi-agent graph
- [ ] Workflow definitions
- [ ] Human-in-the-loop checkpoints
- [ ] Error recovery

### Phase 4: API & Polish (Week 4-5)

- [ ] FastAPI endpoints
- [ ] SSE streaming
- [ ] LangSmith integration
- [ ] Testing & documentation

---

## 10. Contributing

We welcome contributions! This project is designed to be a learning resource and a production-ready implementation of Anthropic's Agent Skills pattern.

### How to Contribute

1. **Fork the repository**
2. **Create a feature branch** (`git checkout -b feature/amazing-feature`)
3. **Implement your changes** following the architecture patterns
4. **Add tests** for your implementation
5. **Commit your changes** (`git commit -m 'feat: add amazing feature'`)
6. **Push to the branch** (`git push origin feature/amazing-feature`)
7. **Open a Pull Request**

### Development Guidelines

- Follow the existing code structure and patterns
- Use Pydantic for all data models
- Add type hints to all functions
- Write tests for new functionality
- Update documentation for new features
- Follow Conventional Commits for commit messages

### Areas for Contribution

- **Agent Implementations**: Complete the individual agent tools and graphs
- **Skills**: Create additional SKILL.md files for new capabilities
- **Testing**: Add unit and integration tests
- **Documentation**: Improve examples and guides
- **Integrations**: Add support for new platforms (GitLab, Bitbucket, etc.)

---

## Summary

This repository provides a comprehensive architectural blueprint for building **DevFlow AI** using:

- 📐 **Anthropic's Agent Skills pattern** (SKILL.md with progressive disclosure)
- 🔄 **Multi-agent architecture** with LangGraph subgraphs
- 🏗️ **Separated agent structure** (each agent has own graph/nodes/tools)
- 📦 **Poetry for dependency management**
- 🛠️ **Makefile for development commands**
- 🚀 **Production-ready patterns** (PostgreSQL, error handling, testing)

### Key Implementation Files

| File | Purpose |
|------|---------|
| `src/agents/base.py` | Base agent class |
| `src/agents/*/graph.py` | Agent subgraph definitions |
| `src/agents/*/tools.py` | Agent tool implementations |
| `src/core/state.py` | Shared state definitions |
| `src/core/skills_loader.py` | SKILL.md parser |
| `skills/*/SKILL.md` | Skill definitions |

### References

- [Anthropic Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Claude API Documentation](https://docs.anthropic.com/)

### Community & Support

- 💬 **Discussions**: Use GitHub Discussions for questions and ideas
- 🐛 **Issues**: Report bugs or request features via GitHub Issues
- 📧 **Contact**: Open to collaboration and feedback

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

<p align="center">
  <b>Built with ❤️ using LangGraph and Anthropic Claude</b>
</p>
