import os
import runpy
os.environ["DEMO"] = "1"
runpy.run_path("app.py", run_name="__main__")