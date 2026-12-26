# Contributing to DataGuard ML

1. Open an issue describing the problem or proposed feature, with a small synthetic example if possible.
2. Fork the repository and create a feature branch.
3. Add tests for changes. Run `python -m unittest discover -s tests -v`.
4. Update the README if behavior or usage changes.
5. Submit a pull request describing what changed and how it was verified.

Avoid sharing private, proprietary or personally identifiable datasets. Use synthetic fixtures to reproduce bugs. Keep core functionality dependency-free unless a design discussion establishes the need for a dependency.

## Planned work

- [x] Configurable additional missing-value tokens
- [ ] Explicit feature-type overrides (categorical overrides implemented; numeric overrides planned)
- [ ] Optional CSV schema validation (required-column presence and finite numeric-value checks implemented; other type and value constraints planned)
- [ ] Sampling and streaming support for larger files
- [ ] Additional numeric drift measures and comparison guidance

The remaining work listed above is proposed, not implemented.
