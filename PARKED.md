# Parked features

Both features are parked, not deleted. The tags are local annotated tags and are not pushed.

## Speaker gate

- Tag: `parked/speaker-gate` = `bf66de3` (last commit with the feature intact)
- Peel commit on main: `8226039`
- Restore: `git revert 8226039`

## Phone mode

- Tag: `parked/phone-mode` = `8226039` (last commit with the feature intact)
- Peel commit on main: `a7f578a`
- Restore: `git revert a7f578a`

Restoring phone mode also needs:

- The Once Upon board's Phone menu back. These shas live in the once-upon-a-diff repo:
  - tag `parked/phone-menu` = `3149b5c7`
  - peel commit `4f46ba40` on OU main
  - restore with `git revert 4f46ba40` (run in that repo)
- The phone deps and installer firewall bits the peel removed. Reverting `a7f578a` brings them back; check the installer afterwards.
