# Changelog

## v4.1 - Optimization pass

### Added
- New V4 training configuration with rank 32 and 7 target modules
- SQL normalization helper for execution alignment
- Self-consistency inference with multi-candidate voting
- Centralized shared model utilities
- Real DB evaluation script for self-consistency analysis

### Fixed
- Corrected run_quick_eval.py sample loading bug
- Fixed defaultdict accumulator initialization bug that caused TypeError
- Replaced deprecated torch_dtype= arguments with dtype= for compatibility

### Documentation
- Added config usage notes and version evolution guide
- Added project optimization report and summary guidance
