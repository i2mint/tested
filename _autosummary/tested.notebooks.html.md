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

| [`CellFuncs`](#tested.notebooks.CellFuncs)()                         | A collection of cell funcs to use with InOut.cells_2_str   |
|--------------------------------------------------------------------------------------|------------------------------------------------------------|
| [`InCellFilter`](#tested.notebooks.InCellFilter)(\*args, \*\*kwargs)    |                                                            |
| [`InOut`](#tested.notebooks.InOut)(In, Out)                      | Get (in, out) pairs of cell contents.                      |
| [`InOutCellFilter`](#tested.notebooks.InOutCellFilter)(\*args, \*\*kwargs) |                                                            |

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
