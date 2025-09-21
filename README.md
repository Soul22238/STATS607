# STATS607 Bootstrap Implementation

## Authors
- Hongda Yuan
- Jingyuan Yang

## Project Structure
This repository contains implementations of bootstrap methods with the following branches:

### Main Branch
Contains paired bootstrap implementation with tests that demonstrate rejection of the null hypothesis using `test_bootstrap_alternative_distribution`.

### Feature Branch: `feat/unpaired-bootstrap`
Contains implementation of unpaired bootstrap methods.

## Testing
All implementations include comprehensive test suites to verify the statistical properties and edge cases of the bootstrap methods.

## Usage
```bash
cd Studio4
pytest test_bootstrap.py
```