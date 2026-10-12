# Double-blind release check

The local package contains no paper-author identifier, affiliation, personal address, GitHub account link, absolute machine path, or repository history found by the audit. Figure PDF creator, producer, date, and XMP metadata were cleared. Public benchmark repository and instance identifiers remain because they define the evaluation rows. The bundled font retains its required third-party attribution and license.

Run before upload:

```bash
python tools/audit_anonymity.py
python tools/check_hashes.py
```

Upload **only this folder** to a fresh anonymous GitHub repository. Use anonymous account and commit metadata. Recheck the public repository page after upload; the local audit cannot inspect GitHub account or commit history.
