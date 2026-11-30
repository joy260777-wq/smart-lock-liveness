# Security review

Read-only review of the tracked files and reachable commit history on `main`, through commit `d3b584738fe0f2cb497f34c751ce63637045e8ab`. The review checked for face photos, datasets, attendance databases, trained embeddings or models, name labels, credentials, personal names, and local filesystem paths. No sensitive literal values are included here.

| Severity | Location | Commit | Finding |
|---|---|---|---|
| LOW | `README.md` | `d3b584738fe0f2cb497f34c751ce63637045e8ab` | Neutral; warns against committing personal face data. No personal data identified. |
| LOW | `MIGRASI_KE_YUNET_SFACE.md` | `d3b584738fe0f2cb497f34c751ce63637045e8ab` | Neutral; no personal names, photos, identity scores, or attendance records identified. |
| LOW | `face_detection_yunet.onnx`, `face_recognition_sface.onnx` | `d3b584738fe0f2cb497f34c751ce63637045e8ab` | Pretrained model binaries are tracked. Inspection found no person-specific embeddings or enrollment data. |
| LOW | Commit metadata | `2590acc6b7b46f5944a8e01d209aa7824de1960f`, `d3b584738fe0f2cb497f34c751ce63637045e8ab` | Author/committer metadata includes a GitHub identity and noreply email address. |

No tracked face photos, datasets, attendance databases, name-label files, attendance embeddings, credentials, API keys, private keys, or absolute local filesystem paths were found in the two reachable commits. Binary model metadata was inspected without writing files.
