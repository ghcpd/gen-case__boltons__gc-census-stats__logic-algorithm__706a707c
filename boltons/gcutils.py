# Copyright (c) 2013, Mahmoud Hashemi
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
#    * Redistributions of source code must retain the above copyright
#      notice, this list of conditions and the following disclaimer.
#
#    * Redistributions in binary form must reproduce the above
#      copyright notice, this list of conditions and the following
#      disclaimer in the documentation and/or other materials provided
#      with the distribution.
#
#    * The names of the contributors may not be used to endorse or
#      promote products derived from this software without specific
#      prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""The Python Garbage Collector (`GC`_) doesn't usually get too much
attention, probably because:

  - Python's `reference counting`_ effectively handles the vast majority of
    unused objects
  - People are slowly learning to avoid implementing `object.__del__()`_
  - The collection itself strikes a good balance between simplicity and
    power (`tunable generation sizes`_)
  - The collector itself is fast and rarely the cause of long pauses
    associated with GC in other runtimes

Even so, for many applications, the time will come when the developer
will need to track down:

  - Circular references
  - Misbehaving objects (locks, ``__del__()``)
  - Memory leaks
  - Or just ways to shave off a couple percent of execution time

Thanks to the :mod:`gc` module, the GC is a well-instrumented entry
point for exactly these tasks, and ``gcutils`` aims to facilitate it
further.

.. _GC: https://docs.python.org/2/glossary.html#term-garbage-collection
.. _reference counting: https://docs.python.org/2/glossary.html#term-reference-count
.. _object.__del__(): https://docs.python.org/2/glossary.html#term-reference-count
.. _tunable generation sizes: https://docs.python.org/2/library/gc.html#gc.set_threshold
"""
# TODO: type survey


import gc
import sys
import time
from collections import Counter

__all__ = ['get_all', 'GCToggler', 'toggle_gc', 'toggle_gc_postcollect',
           'type_census']


def _get_candidate_objects(type_obj, include_subtypes=True):
    """Get the appropriate set of GC-managed objects to scan for instances
    of *type_obj*.

    When the type object itself is tracked by the GC, we can use
    :func:`gc.get_referrers` as an optimization to narrow the search space.
    Otherwise, we fall back to scanning all tracked objects.
    """
    try:
        type_is_tracked = gc.is_tracked(type_obj)
    except AttributeError:
        type_is_tracked = False  # Python 2.6 and below don't get the speedup
    if type_is_tracked:
        ret = list(gc.get_referrers(type_obj))
        if include_subtypes:
            from .typeutils import get_all_subclasses
            for subtype in get_all_subclasses(type_obj):
                ret.extend(gc.get_referrers(subtype))
        return ret
    else:
        return gc.get_objects()


def get_all(type_obj, include_subtypes=True):
    """Get a list containing all instances of a given type.  This will
    work for the vast majority of types out there.

    >>> class Ratking(object): pass
    >>> wiki, hak, sport = Ratking(), Ratking(), Ratking()
    >>> len(get_all(Ratking))
    3

    However, there are some exceptions. For example, ``get_all(bool)``
    returns an empty list because ``True`` and ``False`` are
    themselves built-in and not tracked.

    >>> get_all(bool)
    []

    Still, it's not hard to see how this functionality can be used to
    find all instances of a leaking type and track them down further
    using :func:`gc.get_referrers` and :func:`gc.get_referents`.

    ``get_all()`` is optimized such that getting instances of
    user-created types is quite fast. Setting *include_subtypes* to
    ``False`` will further increase performance in cases where
    instances of subtypes aren't required.

    .. note::

      There are no guarantees about the state of objects returned by
      ``get_all()``, especially in concurrent environments. For
      instance, it is possible for an object to be in the middle of
      executing its ``__init__()`` and be only partially constructed.
    """
    # TODO: old-style classes
    if not isinstance(type_obj, type):
        raise TypeError('expected a type, not %r' % type_obj)
    to_check = _get_candidate_objects(type_obj, include_subtypes=include_subtypes)

    if include_subtypes:
        ret = [x for x in to_check if isinstance(x, type_obj)]
    else:
        ret = [x for x in to_check if type(x) is type_obj]
    return ret


_IS_PYPY = '__pypy__' in sys.builtin_module_names
if _IS_PYPY:
    # pypy's gc is just different, y'all
    del get_all


def type_census(group_by_base=False):
    """Return a :class:`dict` mapping type objects to their instance counts
    among all GC-tracked objects.  This is useful for memory profiling and
    leak detection.

    >>> census = type_census()
    >>> isinstance(census, dict)
    True
    >>> all(isinstance(k, type) for k in census)
    True

    When *group_by_base* is ``True``, counts for subclasses are rolled up
    into their base class entry using :func:`typeutils.get_all_subclasses`.
    This gives a higher-level view of memory distribution across type
    hierarchies.
    """
    counts = Counter()
    for obj in gc.get_objects():
        counts[type(obj)] += 1

    if not group_by_base:
        return dict(counts)

    # roll up subtypes into their base class
    try:
        from .typeutils import get_all_subclasses
    except ImportError:
        return dict(counts)

    grouped = {}
    seen = set()
    for typ in sorted(counts, key=lambda t: t.__name__):
        if typ in seen:
            continue
        subtypes = get_all_subclasses(typ)
        total = counts[typ]
        seen.add(typ)
        for sub in subtypes:
            if sub in counts:
                total += counts[sub]
                seen.add(sub)
        grouped[typ] = total
    return grouped


class GCToggler:
    """The ``GCToggler`` is a context-manager that allows one to safely
    take more control of your garbage collection schedule. Anecdotal
    experience says certain object-creation-heavy tasks see speedups
    of around 10% by simply doing one explicit collection at the very
    end, especially if most of the objects will stay resident.

    Two GCTogglers are already present in the ``gcutils`` module:

    - :data:`toggle_gc` simply turns off GC at context entrance, and
      re-enables at exit
    - :data:`toggle_gc_postcollect` does the same, but triggers an
      explicit collection after re-enabling.

    >>> with toggle_gc:
    ...     x = [object() for i in range(1000)]

    Between those two instances, the ``GCToggler`` type probably won't
    be used much directly, but is documented for inheritance purposes.

    A *callback* can be provided to receive a stats dict on context exit,
    which includes timing and object-count information.  This is useful
    for profiling GC-sensitive code paths:

    >>> stats = {}
    >>> toggler = GCToggler(postcollect=True, callback=lambda s: stats.update(s))
    >>> with toggler:
    ...     y = [dict() for _ in range(100)]
    >>> 'elapsed' in stats
    True
    """
    def __init__(self, postcollect=False, callback=None):
        self.postcollect = postcollect
        self.callback = callback
        self._enter_time = None
        self._enter_obj_count = None
        self.last_stats = None

    def __enter__(self):
        self._enter_obj_count = len(gc.get_objects())
        self._enter_time = time.monotonic()
        gc.disable()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        gc.enable()
        collected = 0
        if self.postcollect:
            collected = gc.collect()

        elapsed = time.monotonic() - self._enter_time
        exit_obj_count = len(gc.get_objects())

        stats = {
            'elapsed': elapsed,
            'collected': collected,
            'enter_obj_count': self._enter_obj_count,
            'exit_obj_count': exit_obj_count,
            'obj_delta': exit_obj_count - self._enter_obj_count,
        }
        self.last_stats = stats
        if self.callback is not None:
            self.callback(stats)


toggle_gc = GCToggler()
"""A context manager for disabling GC for a code block. See
:class:`GCToggler` for more details."""


toggle_gc_postcollect = GCToggler(postcollect=True)
"""A context manager for disabling GC for a code block, and collecting
before re-enabling. See :class:`GCToggler` for more details."""


def gc_log_callback(stats, label=None):
    """A ready-made callback for :class:`GCToggler` that prints a summary
    of GC statistics using :func:`debugutils.brief_repr` formatting.

    Args:
        stats (dict): The stats dict provided by ``GCToggler`` on exit.
        label (str): Optional label to prefix the log line.

    >>> cb = lambda s: gc_log_callback(s, label='test')
    >>> toggler = GCToggler(postcollect=True, callback=cb)
    """
    try:
        from .debugutils import brief_repr
    except ImportError:
        brief_repr = repr
    prefix = ('%s ' % label) if label else ''
    parts = ['%s=%s' % (k, brief_repr(v)) for k, v in stats.items()]
    print('%sGCToggler stats: %s' % (prefix, ', '.join(parts)))
