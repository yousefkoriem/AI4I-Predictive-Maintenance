import sys
sys.path[:0] = ["app", "."]
from streamlit.testing.v1 import AppTest

SCRIPT = "import bootstrap, nav\nfrom app.views import {m}\nnav.build_pages()\n{m}.render()"
for m in ["dashboard", "predict", "batch", "performance", "history", "about"]:
    at = AppTest.from_string(SCRIPT.format(m=m), default_timeout=120).run()
    print(m, "exceptions:", [e.value for e in at.exception])

at = AppTest.from_string(SCRIPT.format(m="predict"), default_timeout=120).run()
at.selectbox(key="in_preset").set_value("Heavy Overstrain (OSF)").run()
at.button[0].click().run()
print("predict metrics:", [x.value for x in at.metric], [e.value for e in at.exception])
at.number_input(key="wi_wear").set_value(100).run()
print("whatif exc:", [e.value for e in at.exception], len(at.dataframe))

at = AppTest.from_string(SCRIPT.format(m="dashboard"), default_timeout=120).run()
print("dashboard metrics after history:", [x.value for x in at.metric], [e.value for e in at.exception])
