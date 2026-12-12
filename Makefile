.PHONY: install test run eval-wound eval-type eval-posture clean

install:          ## install the package with YOLO and test extras
	pip install -e ".[yolo,dev]"

test:             ## run the unit tests (no camera or downloads needed)
	pytest -q

run:              ## start the bedside app
	derma

eval-wound:       ## bedsore classifier on data/
	derma-eval wound --data data/ --all-weights

eval-type:        ## open-wound typing on wounds/
	derma-eval wound-type --data wounds/

eval-posture:     ## posture on posture_data/
	derma-eval posture --data posture_data/

clean:
	rm -rf build *.egg-info .pytest_cache out
	find . -name __pycache__ -prune -exec rm -rf {} +
