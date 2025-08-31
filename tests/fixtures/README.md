# Test Fixtures

This directory contains test files for the semtools parse functionality.

## Available Test Files

- `sample.txt` - Basic text document for testing text parsing and markdown formatting
- `sample.pdf` - Simple PDF document with structured content and multiple paragraphs
- `sample.docx` - Microsoft Word document with headings, bullet points, and formatted text

## Usage

These fixtures are used by:
- Unit tests to verify backend functionality
- Manual testing during development
- Integration tests for document processing pipelines

## Adding New Test Files

When adding new test fixtures:
1. Keep files small (< 100KB) for fast testing
2. Include variety of content types (text, tables, images)  
3. Add corresponding expected outputs where applicable
4. Document the purpose of each fixture in this README