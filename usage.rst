Usage
=====

Install dependencies and train with a permitted copy of WineQT.csv:

.. code-block:: bash

   python -m pip install -r requirements-dev.txt
   python -m vinopredict.train --data WineQT.csv --output artifacts/model.joblib
   python -m uvicorn vinopredict.api:app --host 127.0.0.1 --port 8000

Visit http://127.0.0.1:8000/docs to try the API.
Use matching versions of model dependencies. Only load trusted artifacts;
joblib deserialization can execute code.

Docker
------

.. code-block:: bash

   docker build -t vinopredict .
   docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/artifacts:/models:ro" vinopredict

Testing
-------

.. code-block:: bash

   python -m pytest -q
   python -m sphinx -W -b html . _build/html

The test fixture is synthetic and supplies no evidence of real model accuracy.
See the README for the input schema and additional examples.
