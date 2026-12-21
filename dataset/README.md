# Crew Face Enrollment Dataset

Private face images stored here are ignored by `.gitignore`.
Use the **Crew Enrollment** tab in the dashboard or run:

```bash
python face_enrollment/enroll.py --name "Capt. Rivera" --role pilot --samples 6
```

Folder layout:
```text
dataset/
├── enrolment_roster.json
├── pilot/<slug>/*.jpg
├── copilot/<slug>/*.jpg
└── cabin_crew/<slug>/*.jpg
```

