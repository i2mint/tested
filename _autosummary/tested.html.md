# tested

General python testing utils

A little tour…

Let’s start with `validate_codec`, a function to test encoder/decoder pairs.

```pycon
>>> from tested import validate_codec
```

`pickle.dumps/pickle.loads` is the default encoder/decoder pair.
You can pickle lists, and datetime objects

```pycon
>>> validate_codec([1, 2, 3])
True
>>> from datetime import datetime
>>> validate_codec(datetime.now())
True
```

But you can’t pickle a lambda function

```pycon
>>> validate_codec(lambda x: x)
False
```

```pycon
>>> from functools import partial
>>> import json
>>> validate_jsonability = partial(validate_codec, coder=json.dumps, decoder=json.loads)
```

You can jsonize lists and dicts

```pycon
>>> assert validate_jsonability([1, 2, 3])
>>> assert validate_jsonability({'a': 1, 'b': {'c': [1, 2, 3]}})
```

You can’t jsonize datetime objects

```pycon
>>> from datetime import datetime
>>> validate_jsonability(datetime.now())
False
```

See `validate_codec` docs for more examples.

### Modules

| [`codecs`](tested.codecs.html.md#module-tested.codecs)           | Tools to test codecs -- i.e. serialization/deserialization pairs.   |
|----------------------------------------------------------------------------------------|---------------------------------------------------------------------|
| [`local_files`](tested.local_files.html.md#module-tested.local_files) | Utils for testing with local files.                                 |
| [`ml`](tested.ml.html.md#module-tested.ml)                   | Testing utils for ML                                                |
| [`multiple`](tested.multiple.html.md#module-tested.multiple)       | Utils to test multiple modules and dependencies                     |
| [`notebooks`](tested.notebooks.html.md#module-tested.notebooks)     | Tools for testing with notebooks.                                   |
| [`util`](tested.util.html.md#module-tested.util)               | Util functions                                                      |
