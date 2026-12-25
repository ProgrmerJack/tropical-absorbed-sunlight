"""Shared functions of all analyses: files, months, statistics, grids, satellites, models, and the relation
between the ocean and the sunlight that Earth absorbs.

A monthly series is a pandas Series whose index holds months as text ("2019-01"). Sunlight is in W m-2, counted
as absorbed (minus reflected) unless a name says otherwise. A period is a pair of months, both included.
"""
