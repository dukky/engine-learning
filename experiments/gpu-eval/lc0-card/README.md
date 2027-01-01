# Lc0 on the card against our engines on the CPU (questions 120 to 126)

Rules, sizes and results: `../../t80-bootstrap/MATCHES.md`. `build.sh` builds both engines and pins every file by its hash; `session.sh "YYYY-MM-DD HH:MM"` plays by itself from that
UTC time whenever the card is idle; `chunk.py` is one turn of at most 20 minutes, `chunk.py status` the scores so far. A file `STOP` in the job's folder makes it leave after the game being played.
