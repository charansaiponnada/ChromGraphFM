# Repeat the study. Each target runs one script. See docs/USER_GUIDE.md.
PY ?= .venv/bin/python
RUN ?= full_seed1

.PHONY: test data train eval probe neutral decide sensitivity labels downstream
test:        ; $(PY) tests/run_all.py
data:        ; $(PY) scripts/build_data.py --full
train:       ; $(PY) scripts/pretrain.py --arm $(word 1,$(subst _seed, ,$(RUN))) --seed $(lastword $(subst _seed, ,$(RUN)))
eval:        ; $(PY) scripts/evaluate.py --run $(RUN)
probe:       ; $(PY) scripts/probe.py --run $(RUN)
neutral:     ; $(PY) scripts/eval_neutral_local.py --run $(RUN)
decide:      ; $(PY) scripts/decide.py claims --recipe v1
sensitivity: ; $(PY) scripts/sensitivity.py
labels:      ; $(PY) scripts/window_labels.py && $(PY) scripts/encode_labels.py
downstream:  ; $(PY) scripts/window_probe.py fit --run $(RUN)
