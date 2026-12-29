# tested.ml

Testing utils for ML

### Functions

| [`estimator_kind`](#tested.ml.estimator_kind)(estimator)                        | Returns the kind (string) of an Estimator                                                                                             |
|---------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| `get_learner`(learner)                                                                            |                                                                                                                                       |
| [`get_model_action_and_equivalence_scorer`](#tested.ml.get_model_action_and_equivalence_scorer)(...)     | Returns a default (model_action, equivalence_scorer) for a given model_action It will return the model_action as is if not a learner. |
| `get_xy_factory_for_estimator`(estimator)                                                         |                                                                                                                                       |
| [`keys_aligned_list`](#tested.ml.keys_aligned_list)(iterable_spec, keys)           | Get an iterable that is aligned with the keys iterable, and verify that it is so.                                                     |
| [`learner_equivalence`](#tested.ml.learner_equivalence)(learner_1, learner_2[, ...]) | Returns an score that measures how much the two learners are equivalent.                                                              |
| [`train_test_split_keys`](#tested.ml.train_test_split_keys)(keys[, key_to_tag, ...])   | Split keys into train and test lists.                                                                                                 |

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
