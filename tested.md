> built 2026-12-29 19:01 UTC from 51593de (master) · tested 0.1.25. Details: build_info.json

# index.html.md

# tested

General python testing utils

To install:	`pip install tested`

# A little tour…

## validate_codec

Let’s start with `validate_codec`, a function to test encoder/decoder pairs.

```python
>>> from tested import validate_codec
```

`pickle.dumps/pickle.loads` is the default encoder/decoder pair.
You can pickle lists, and datetime objects

```python
>>> validate_codec([1, 2, 3])
True
>>> from datetime import datetime
>>> validate_codec(datetime.now())
True
```

But you can’t pickle a lambda function

```python
>>> validate_codec(lambda x: x)
False
>>> from functools import partial
>>> import json
>>> validate_jsonability = partial(validate_codec, coder=json.dumps, decoder=json.loads)
```

You can jsonize lists and dicts

```python
>>> assert validate_jsonability([1, 2, 3])
>>> assert validate_jsonability({'a': 1, 'b': {'c': [1, 2, 3]}})
```

You can’t jsonize datetime objects

```python
>>> from datetime import datetime
>>> validate_jsonability(datetime.now())
False
```

See [`validate_codec` docs](https://i2mint.github.io/tested/module_docs/tested/codecs.html#tested.codecs.validate_codec)
for more examples.


# api.html.md

# API reference

| [`tested`](_autosummary/tested.html.md#module-tested)   | General python testing utils   |
|-------------------------------------------------------------------------|--------------------------------|


# _autosummary/tested.html.md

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

| [`codecs`](_autosummary/tested.codecs.html.md#module-tested.codecs)           | Tools to test codecs -- i.e. serialization/deserialization pairs.   |
|----------------------------------------------------------------------------------------|---------------------------------------------------------------------|
| [`local_files`](_autosummary/tested.local_files.html.md#module-tested.local_files) | Utils for testing with local files.                                 |
| [`ml`](_autosummary/tested.ml.html.md#module-tested.ml)                   | Testing utils for ML                                                |
| [`multiple`](_autosummary/tested.multiple.html.md#module-tested.multiple)       | Utils to test multiple modules and dependencies                     |
| [`notebooks`](_autosummary/tested.notebooks.html.md#module-tested.notebooks)     | Tools for testing with notebooks.                                   |
| [`util`](_autosummary/tested.util.html.md#module-tested.util)               | Util functions                                                      |


# _autosummary/tested.codecs.html.md

# tested.codecs

Tools to test codecs – i.e. serialization/deserialization pairs

`validate_codec`: a function to test encoder/decoder pairs.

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

### Functions

| `always_true`(obj, decoded_obj)                                                             |                                |
|---------------------------------------------------------------------------------------------|--------------------------------|
| `encode_and_decode`(obj[, coder, decoder])                                                  |                                |
| `return_object_itself`(obj)                                                                 |                                |
| [`validate_codec`](_autosummary/tested.codecs.html.md#tested.codecs.validate_codec)(obj[, coder, decoder, ...]) | Validate a coder/decoder pair. |

### tested.codecs.validate_codec(obj, coder=<built-in function dumps>, decoder=<built-in function loads>, command=<function return_object_itself>, comparison=<function always_true>, caught_errors=(<class 'Exception'>, ))

Validate a coder/decoder pair.

Encodes the input `obj` with `coder`, then `decodes` the encoded object,
returning `comparison(command(obj), command(decoded_obj))`.
If an exception is raised, that is caught by `caught_errors`, `False` will be
returned.

* **Parameters:**
  * **obj** – Object that should be serialized/encoded then deserialized/decoded
  * **coder** – The serializer.
  * **decoder** – The deserializer.
  * **command** – Function to apply to both obj and decoded_obj before comparing
  * **comparison** – Function that will be called on (obj, decoded_obj)
  * **caught_errors** – The exception types to catch (and return False)
* **Returns:**
  Whatever comparison returns

#### NOTE
The `command` function is not necessary since a custom comparison function
could be made to apply such a function to the obj and decoded_obj before comparing.
We provide command though, because it allows the user to set a comparison function,
but vary what is being compared.
For instance, we may want to use `==` (i.e. `operator.eq`) as our comparison
function, but apply this not to the objects themselves, but to some results
of operating with or on them.
For example, say you may not want to compare `func == decoded_func`, but instead
`func(42) == decoded_func(42)`.
In that case, you would specify `command=lambda f: f(42)`.

To demo how `validate_codec` works, we’ll import two classes, and print their
code below. The reason we don’t define them inline is because pickle can’t
be used inside a module where the type of the object to pickle is defined.

```pycon
>>> from tested.tests.objects_for_testing import A, B
>>> import inspect
>>> print(inspect.getsource(A))
class A:
    def __init__(self, x):
        self.x = x

    def __add__(self, other):
        return self.x + other

>>> print(inspect.getsource(B))
class B(A):
    def __eq__(self, other):
        return self.x == other.x
```

Let’s make a few objects to test with:

```pycon
>>> a_list = [1,2,3]
>>> a_tuple = (1, 2, 3)
>>> a = A(42)
>>> b = B(42)
```

Out-of-the-box, the only thing that `validate_codec` validates, is the ability of
a coder/decoder pair to serialize, then deserialize an object.

```pycon
>>> assert validate_codec(a_list)
>>> assert validate_codec(a)
```

The default `coder` and `decoder` are `pickle.dumps` and `pickle.loads`
respectively, so you wouldn’t be able to pickle a lambda function, for instance:

```pycon
>>> assert not validate_codec(lambda x: x)
```

The real usage of `validate_codec` though is to use `functools.partial` to fix the
arguments to those that make sense for the codec and objects to be coded and decoded.

Say for example, that we want to use equality `==` to compare the original object
with the decoded one. In that case, we’d do this:

```pycon
>>> from functools import partial
>>> from operator import eq
>>>
>>> equality_validator = partial(validate_codec, comparison=eq)
>>> assert equality_validator(a_list)
>>> assert not equality_validator(a)
>>> assert equality_validator(b)
```

The instance `a` of `A` didn’t pass validation because by default, python objects
compare on the basis of their `id`, which is a low level unique reference (
integer) of an object.
It worked with `a_list` and with `b` because these have their own definition of
equality that bipasses `id`.

If we wanted to force the comparison based on `id` anyway, we could do it like this:

```pycon
>>> id_equality_validator = partial(validate_codec, command=id, comparison=eq)
>>> assert not id_equality_validator(a_list)
>>> assert not id_equality_validator(a)
>>> assert not id_equality_validator(b)
```

The `id`-based comparison above was just meant for illustration.
I can’t think of any use case where it would be useful.
On the other hand, the `command` argument has it’s uses.

Here is now the crux of the matter: Functional equivalence.

No matter what anyone tells you, objects are useless in and of themselves.
It’s their use, their behavior, that matters.
Therefore, when you decode an object, you’re not really looking for the exact
same object that was encoded.
We’ve seen that in fact, from the point of view of low level concerns such as
the `id`, you’ll never get the exact same object.
What you should expect to get though, is some equivalence from the behavior point
of view.
That is, you need to be able to rely on getting “the same” results when operating
with the decoded object.

This is where `command` and `comparison` come in.

`command` specifies what operation(s) you want to be able to do on the decoded
object, and `comparison` specifies how you compare the results of carrying out
those same operations on the original object and the decoded one.

Note that `A` (and therefore `B`) have been defined so that we can sum instances
with a number:

```pycon
>>> a + 1
43
```

If what I really want out of my `A` and `B` instances is to add a number to it,
I can validate that like so:

```pycon
>>> equivalence_validator = partial(
...     validate_codec,
...     command=lambda obj: obj + 1,
...     comparison=eq
... )
>>> assert equivalence_validator(a)
>>> assert equivalence_validator(b)
```

So far, we’ve only used the default `pickle` encoder and decoders.
Let’s try out another pair.

```pycon
>>> import array
>>> import struct
>>> from functools import partial
>>>
>>> def float_encoder(a):
...     return struct.pack(len(a) * 'f', *a)
...
>>> def float_decoder(b):
...     n = struct.calcsize('f')
...     return list(struct.unpack(int(len(b) / n) * 'f', b))
>>>
>>> a_list = [1, 2, 3]
>>> a_tuple = (1, 2, 3)
>>> an_array_of_floats = array.ArrayType('f', [1 / 100, 100])
>>> an_array_of_doubles = array.ArrayType('d', [1 / 100, 100])
>>>
>>> float_validator = partial(
...     validate_codec,
...     coder=float_encoder,
...     decoder=float_decoder,
...     comparison=eq
... )
>>>
>>> assert float_validator(a_list)
>>> assert not float_validator(a_tuple)
>>> assert not float_validator(an_array_of_floats)
```

The reason why `a_tuple` and `an_array_of_floats` don’t validate is because
array_codec decodes all iterables as lists, which are then compared to
a tuple and an array (different types)
Instead of using eq here, we should compare all elements individually:

```pycon
>>> all_equal = lambda x, y: all(xi == yi for xi, yi in zip(x, y))
>>> float_validator_2 = partial(float_validator, comparison=all_equal)
>>> assert float_validator_2(a_list)
>>> assert float_validator_2(a_tuple)
>>> assert float_validator_2(an_array_of_floats)
>>> # but...
>>> assert not float_validator_2(an_array_of_doubles)
```

Why?
Because we’re using ‘f’ formatting spec, which is a float with 4 bytes
yet the array is uses ‘d’ formatting (for doubles)
It’s easy to get into a… pickle of comparison comparing floats to doubles.
We should probably use math.isclose to compare instead…

```pycon
>>> import math
>>> all_are_close = lambda x, y: all(
...     math.isclose(xx, yy, rel_tol=1e-6) for xx, yy in zip(x, y)
... )
>>>
>>> float_validator_3 = partial(float_validator, comparison=all_are_close)
>>> assert float_validator_3(a_list)
>>> assert float_validator_3(a_tuple)
>>> assert float_validator_3(an_array_of_floats)
>>> assert float_validator_3(an_array_of_doubles)  # works with doubles now!
```


# _autosummary/tested.local_files.html.md

# tested.local_files

Utils for testing with local files.

Things like:

Making folder paths (and ensuring things about them):

```pycon
>>> import os
>>> f = temp_dirpath()
>>> assert os.path.isdir(f)  # the directory exists (by default)
>>> assert dir_is_empty(f)  # ... and is empty (by default)
```

Making file paths (and ensuring things about them):

```pycon
>>> filepath = temp_filepath()
>>> containing_dirpath = os.path.dirname(filepath)
>>> assert os.path.isdir(containing_dirpath)
```

### Functions

| [`dir_is_empty`](_autosummary/tested.local_files.html.md#tested.local_files.dir_is_empty)(dirpath)                       |                                                                                                                                         |
|----------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------|
| [`empty_dir`](_autosummary/tested.local_files.html.md#tested.local_files.empty_dir)(dirpath)                          | Empty a directory of it's contents (and recreated the directory)                                                                        |
| [`non_empty_tail`](_autosummary/tested.local_files.html.md#tested.local_files.non_empty_tail)(path)                        | The tail of the path, disregarding trailing slash if present.                                                                           |
| [`temp_dirpath`](_autosummary/tested.local_files.html.md#tested.local_files.temp_dirpath)([subpath, ensure_exists, ...]) | Get a fresh temporary folder path with assurances about existence and emptiness.                                                        |
| [`temp_filepath`](_autosummary/tested.local_files.html.md#tested.local_files.temp_filepath)([filename, subdir, ...])      | Make a temp filepath, ensuring (by default) that the containing directories exist, and (optionally) that the file doesn't exist either. |

### tested.local_files.dir_is_empty(dirpath)

* **Parameters:**
  **path**
* **Returns:**

```pycon
>>> dirpath = temp_dirpath(ensure_is_empty=True)
>>> dir_is_empty(dirpath)
True
```

### tested.local_files.empty_dir(dirpath)

Empty a directory of it’s contents (and recreated the directory)

#### NOTE
This means that the directory creation date will be now.

### tested.local_files.non_empty_tail(path)

The tail of the path, disregarding trailing slash if present.

If / is the separator, this means:

```text
This/is/a/path -> path
This/is/a/path/ -> path
```

```pycon
>>> path = os.path.join('This', 'is', 'a', 'path')
>>> non_empty_tail(path)
'path'
>>> non_empty_tail(path + os.path.sep)
'path'
```

### tested.local_files.temp_dirpath(subpath='tempdir', ensure_exists=True, ensure_is_empty=True)

Get a fresh temporary folder path with assurances about existence and emptiness.

* **Parameters:**
  * **subpath** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The (relative) name of the folder.
  * **ensure_exists** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool) | [`None`](https://docs.python.org/3/builtins/constants.html#None))
  * **ensure_is_empty** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool) | [`None`](https://docs.python.org/3/builtins/constants.html#None))
* **Returns:**
  A path (string) of a directory in a temporary
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – if asked to empty or remove the temporary directory itself, or a
  folder outside of it (`ensure_is_empty=False` empties nothing)

```pycon
>>> import os
>>> from tested.local_files import temp_dirpath, non_empty_tail, dir_is_empty
>>>
>>> f = temp_dirpath()
>>> assert non_empty_tail(f) == 'tempdir'
>>> f = temp_dirpath('your_choice_of_a_dirname')
>>> assert non_empty_tail(f) == 'your_choice_of_a_dirname'  # the directory name is indeed what you asked for
>>> assert os.path.isdir(f)  # the directory exists!
>>> assert dir_is_empty(f)  # ... and is empty
>>> assert os.listdir(f) == []  # see!
```

Let’s write stuff in it:

```pycon
>>> import pathlib
>>> p = pathlib.Path(f)
>>> contents = 'hello world!'
>>> assert p.joinpath('temp_file.txt').write_text(contents) == len(contents)
>>> assert p.joinpath('temp_file.txt').read_text() == contents
>>> assert os.listdir(f) == ['temp_file.txt']
```

By default `ensure_is_empty=True`, so you got an empty directory. But if you say False…

```pycon
>>> ff = temp_dirpath('your_choice_of_a_dirname', ensure_is_empty=False)
>>> assert ff == f  # same path as before, but...
>>> assert not dir_is_empty(f)
>>> assert os.listdir(f) == ['temp_file.txt']
>>>
>>>
>>> ff = temp_dirpath('your_choice_of_a_dirname', ensure_is_empty=True)
>>> assert ff == f  # same path as before, but...
>>> assert os.listdir(f) == []
```

By default `ensure_exists=True`, but the value could be:

- None; meaning don’t even check
- False; meaning check, and if it exists, remove it

```pycon
>>> ff = temp_dirpath('your_choice_of_a_dirname', ensure_exists=None)
>>> assert ff == f  # same path as before
>>> assert os.path.isdir(ff)
>>>
>>> f = temp_dirpath('your_choice_of_a_dirname', ensure_exists=False)
>>> assert not os.path.isdir(f)
```

### tested.local_files.temp_filepath(filename='temp_file', subdir='temp_filepaths/', ensure_containing_dirs_exist=True, ensure_file_does_not_exist=False)

Make a temp filepath, ensuring (by default) that the containing directories exist,
and (optionally) that the file doesn’t exist either.

Raises `ValueError` if asked to remove (`ensure_file_does_not_exist`) a file that
is not inside the temporary directory.

```pycon
>>> filepath = temp_filepath()
>>> containing_dirpath = os.path.dirname(filepath)
>>> assert os.path.isdir(containing_dirpath)
>>> filepath = temp_filepath('my_own_name.txt')
>>> assert os.path.basename(filepath) == 'my_own_name.txt'
```

Let’s write something in that file.

```pycon
>>> _ = Path(filepath).write_text('hello file!')  # but we can write in it
>>> assert os.path.isfile(filepath)  # and now it exists
>>> assert Path(filepath).read_text() == 'hello file!'  # here's what we wrote
```

If you ask for that filepath again (a short time later), you’ll get the same filepath,
and the file will already exist. If you want to check if the file exists and delete it
if it does, use `ensure_file_does_not_exist==True`:

```pycon
>>> assert os.path.isfile(filepath)  # before
>>> filepath2 = temp_filepath('my_own_name.txt', ensure_file_does_not_exist=True)
>>> assert filepath2 == filepath
>>> assert not os.path.isfile(filepath)  # after (it doesn't exist!)
```


# _autosummary/tested.ml.html.md

# tested.ml

Testing utils for ML

### Functions

| [`estimator_kind`](_autosummary/tested.ml.html.md#tested.ml.estimator_kind)(estimator)                        | Returns the kind (string) of an Estimator                                                                                             |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| `get_learner`(learner)                                                                            |                                                                                                                                       |
| [`get_model_action_and_equivalence_scorer`](_autosummary/tested.ml.html.md#tested.ml.get_model_action_and_equivalence_scorer)(...)     | Returns a default (model_action, equivalence_scorer) for a given model_action It will return the model_action as is if not a learner. |
| `get_xy_factory_for_estimator`(estimator)                                                         |                                                                                                                                       |
| [`keys_aligned_list`](_autosummary/tested.ml.html.md#tested.ml.keys_aligned_list)(iterable_spec, keys)           | Get an iterable that is aligned with the keys iterable, and verify that it is so.                                                     |
| [`learner_equivalence`](_autosummary/tested.ml.html.md#tested.ml.learner_equivalence)(learner_1, learner_2[, ...]) | Returns an score that measures how much the two learners are equivalent.                                                              |
| [`train_test_split_keys`](_autosummary/tested.ml.html.md#tested.ml.train_test_split_keys)(keys[, key_to_tag, ...])   | Split keys into train and test lists.                                                                                                 |

### tested.ml.estimator_kind(estimator)

Returns the kind (string) of an Estimator

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### tested.ml.get_model_action_and_equivalence_scorer(model_action)

Returns a default (model_action, equivalence_scorer) for a given model_action
It will return the model_action as is if not a learner.
If a learner, it will try to figure out a default model_action for it.

### tested.ml.keys_aligned_list(iterable_spec, keys)

Get an iterable that is aligned with the keys iterable, and verify that it is so.

```pycon
>>> keys_aligned_list(lambda x: x * 2, keys=[1, 2, 3])
[2, 4, 6]
>>> keys_aligned_list([2, 4, 6], keys=[1, 2, 3])
[2, 4, 6]
>>> assert keys_aligned_list(None, keys=[1, 2, 3]) is None
```

* **Parameters:**
  * **iterable_spec**
  * **keys**
* **Returns:**

### tested.ml.learner_equivalence(learner_1, learner_2, xy=None, model_action=None, equivalence_scorer=None)

Returns an score that measures how much the two learners are equivalent.
The user can specify what data to use (`xy`) to fit the learners,
what action to take on the fitted model (`model_action`),
and what function to apply to the two results to compute the final score.

But the user doesn’t HAVE to specify all that usually (if the learners are
all proper sklearn estimators) – instead, the function will try to figure
out defaults for any of these if not given.

```pycon
>>> from sklearn.linear_model import LinearRegression as Regressor
>>> from sklearn.linear_model import RidgeClassifier as Classifier
>>> from sklearn.decomposition import PCA as UnsupervisedTransformer
>>>
>>> from tested.ml import learner_equivalence
>>>
>>> for learner in (Regressor, Classifier, UnsupervisedTransformer):
...     # assert that a learner is equivalent to itself
...     assert learner_equivalence(learner, learner)
```

### tested.ml.train_test_split_keys(keys, key_to_tag=None, key_to_group=None, `*`, test_size=None, train_size=None, random_state=None, n_splits=1)

Split keys into train and test lists.

The `train_keys` and `test_keys` are disjoint and taken from `keys`.

Specifying `key_to_tag` (a function or iterable) ensures that `tags` will be
well distributed in both train and test.

Specifying `key_to_group` (a function or iterable) ensures **on the contrary**
that keys of a same group will be entirely in train **or (exclusive)** in
test – not both.

* **Parameters:**
  * **keys** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)) – keys to be split
  * **key_to_tag** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – keys-aligned iterable of tags (a.k.a y/classes in
    sklearn speak) or function to compute these from keys
  * **key_to_group** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – keys-aligned iterable of groups or function to compute
    these from keys
    :return a `(train_keys, test_keys)` pair (all elements of keys) if `n_splits=1`,
    and a generator of such pairs if not.

Note that in the doctest below, we take `keys=[7, 14, 21, ...]` to show that
it’s not about `[0, 1, 2, ...]` indices only, but ANY keys
(even non numerical – like filepaths, DB selectors, etc.)

```pycon
>>> keys = range(7, 7 + 100 * 7, 7)  # [7, 14, 21, ..., 700]
>>> def mod5(x):
...     return x % 5
>>> train_keys, test_keys = train_test_split_keys(keys, key_to_group=mod5,
...     train_size=.5, random_state=42)
```

Observe here that though `train_size=.5`, the proportion is not 50/50.
That’s because the group constraint, imposed by the key_to_group argument
produces only 5 groups.

```pycon
>>> len(train_keys), len(test_keys)
(40, 60)
```

But especially, see that though there’s a lot of train and test indices,
within train, there’s only 2 unique groups (all 0 or 3 modulo 5)
and only 3 unique groups (1, 2, 4 modulo 5) within test indices.

```pycon
>>> assert set(map(mod5, train_keys)) == {0, 3}
>>> assert set(map(mod5, test_keys)) == {1, 2, 4}
```


# _autosummary/tested.multiple.html.md

# tested.multiple

Utils to test multiple modules and dependencies

### Functions

| `ensure_path`(module)                             |    |
|---------------------------------------------------|----|
| `multiple_pytests_command_str`(\*modules_to_test) |    |
| `multiple_pytests_commands`(\*modules_to_test)    |    |
| `run_multiple_pytests`(\*modules_to_test[, ...])  |    |


# _autosummary/tested.notebooks.html.md

# tested.notebooks

Tools for testing with notebooks.

We often test our stuff somewhere in a notebook.

Since we already spent time doing that, how can we get more out of the investment
by making our work more reusable?

Ideas.

Gather the relevant cells and generate a string that can be pasted into a test
: module/function. Problems:

- Getting the right environment (imports, data, etc.)
- asserting (can use out cells sometimes, but sometimes harder)

For doctests? Change comments to markdown text and code to doctests.

Links to check out:

- [https://semaphoreci.com/blog/test-jupyter-notebooks-with-pytest-and-nbmake](https://semaphoreci.com/blog/test-jupyter-notebooks-with-pytest-and-nbmake)

### Classes

| [`CellFuncs`](_autosummary/tested.notebooks.html.md#tested.notebooks.CellFuncs)()                         | A collection of cell funcs to use with InOut.cells_2_str   |
|--------------------------------------------------------------------------------------|------------------------------------------------------------|
| [`InCellFilter`](_autosummary/tested.notebooks.html.md#tested.notebooks.InCellFilter)(\*args, \*\*kwargs)    |                                                            |
| [`InOut`](_autosummary/tested.notebooks.html.md#tested.notebooks.InOut)(In, Out)                      | Get (in, out) pairs of cell contents.                      |
| [`InOutCellFilter`](_autosummary/tested.notebooks.html.md#tested.notebooks.InOutCellFilter)(\*args, \*\*kwargs) |                                                            |

### *class* tested.notebooks.CellFuncs

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A collection of cell funcs to use with InOut.cells_2_str

#### *static* assertion_when_it_works(in_, out_, fallback=<function CellFuncs.<lambda>>, globals_=None, locals_=None)

```pycon
>>> CellFuncs.assertion_when_it_works("3 + 4", 7)
'assert (3 + 4) == (7)\n'
>>> CellFuncs.assertion_when_it_works("dict(a=1, b=2)", {'a': 1, 'b': 2})
"assert (dict(a=1, b=2)) == ({'a': 1, 'b': 2})\n"
```

And if the left and right are not equal when evaluated,
by default (fallback) just the 

```
in_
```

 is returned

```pycon
>>> CellFuncs.assertion_when_it_works("dict(a=1, b=2)", "is not equal to this")
'dict(a=1, b=2)'
```

#### *static* out_as_comment(in_, out_, prefix='# Out: ')

Insert 

```
out_
```

 cell as comment after 

```
in_
```

### *class* tested.notebooks.InCellFilter(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

### *class* tested.notebooks.InOut(In, Out)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Get (in, out) pairs of cell contents.

> In a notebook, do:

> ```text
> t = InOut(In, Out)
> ```

> `In` and `Out` are automatically available in a notebook.

> Now you can access (in, out) pairs with `t[k]` where `k` can be an integer, a slice,
> or a list/iterable of integers, or a (in, or (in, out) filter) function.

> ### Examples

> ```text
>     t[4]  # the (in, out) cell for idx=4

>     print(t.cells_2_str(t[10:20])

>     print(t.cells_2_str(t[[77, 86, 99, 87, 89]],
>             cell_func=CellFuncs.assertion_when_it_works))

>     # number of in_ cells that have exactly one line
>     len(t[lambda in_: len(in_.split('
> ')) == 1])

>     # number of out cells that are not None
>     len(t[lambda in_, out_: out_ is not None])
> ```

#### *static* cells_2_str(cells_list, cell_func=<function CellFuncs.out_as_comment>, sep='\\n')

Get a string out of a list of cells.
Probably the main utility of InOut.

#### *classmethod* from_locals(\_locals)

A convenience function to get an InOut.

Pretty much only one way to call it, from your notebook, do this:

```text
t = InOut(locals())
```

### *class* tested.notebooks.InOutCellFilter(\*args, \*\*kwargs)

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)


# _autosummary/tested.util.html.md

# tested.util

Util functions


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-29 19:01 UTC** from commit 51593de on branch master, for **tested 0.1.25** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.25) is behind the latest release on PyPI (0.1.26): `pip install tested` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 51593de2e38e2219bdc162cdc46d983f4dda2165 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/tested         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/tested                                                                 |
| Run          | 52591464522                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 51593de2e38e2219bdc162cdc46d983f4dda2165 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #006e5b                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.1.26, newer than the documented version (0.1.25).

## Reproduce

```bash
git clone https://github.com/i2mint/tested && cd tested
git checkout 51593de2e38e2219bdc162cdc46d983f4dda2165
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


