*********
Changelog
*********

Version 1.6.0 (2026-12-16)
==========================

**New features:**

- Add :code:`animate_trajectories` to animate trajectories frame-by-frame, optionally colored by per-pedestrian values (e.g., speed or Voronoi density) and with fading trails.
- Add :code:`animate_voronoi_cells` to animate the individual Voronoi cells, colored by e.g. the density, optionally with the pedestrian positions.
- Add :code:`animation_to_jshtml` to embed animations with playback controls in notebooks, with frames reduced to 256 colors, which makes them less than half the size of matplotlib's :code:`to_jshtml`.

**What's changed:**

- Require pandas >= 3.0.
- Speed up Voronoi-based profiles (:attr:`DensityMethod.VORONOI`, :attr:`SpeedMethod.VORONOI`, :attr:`SpeedMethod.ARITHMETIC`) and :func:`~compute_grid_cell_polygon_intersection_area` with a spatial index: only grid cells and Voronoi polygons that overlap are intersected. Results are unchanged.
- Restructure the user guide: it is split into topic notebooks (measurement setup, loading trajectories, preprocessing, analysis, working with results) and starts with a workflow overview. The fundamental diagram notebooks are now showcases in the user guide, and the methods section was removed. As a result, the URLs of these documentation pages changed.

**Fixes:**

- Fix error in acceleration computation. This may change results from :code:`compute_individual_acceleration` and :code:`compute_mean_acceleration_per_frame`.
- Fix missed crossings when a pedestrian's position lies just beyond a measurement line. This may change results from :code:`compute_n_t`, :code:`compute_flow`, and :code:`compute_time_distance_line`.
- Fix duplicate columns in :code:`plot_voronoi_cells`: When plotting Voronoi cells, the function now correctly handles cases where duplicate columns may arise in the output DataFrame, ensuring that each column is unique and accurately represents the corresponding data.
- Minor improvements in documentation, e.g., ensuring correct rendering of equations.


Version 1.5.2 (2026-12-11)
==========================

- Fix missed crossings when a pedestrian's position lies just beyond a measurement line. This may change results from :code:`compute_n_t`, :code:`compute_flow`, and :code:`compute_time_distance_line`.

Version 1.5.1 (2026-07-21)
==========================

**Fixes:**

- Fix duplicate columns in :code:`plot_voronoi_cells`: When plotting Voronoi cells, the function now correctly handles cases where duplicate columns may arise in the output DataFrame, ensuring that each column is unique and accurately represents the corresponding data.
- Minor improvements in documentation, e.g., ensuring correct rendering of equations.

Version 1.5.0 (2026-06-02)
==========================

**New features:**

- Add new preprocessing methods for cleaning trajectory data before analysis:
    * Project trajectories into walkable area
    * Added functions for outlier and anomaly detection
- Add method to compute RSET maps

**What's changed:**

- Add support for Python 3.14
- Improved Voronoi polygon computation with ~45% runtime improvement:
    * Behavioral change: :func:`~compute_individual_voronoi_polygons` now computes Voronoi cells for frames with fewer than 4 pedestrians.
    Previously, with :code:`use_blind_points=False`, such frames were skipped. The :code:`use_blind_points` parameter is now deprecated and has no effect.
    If you need to replicate the old behavior, filter the results manually:

    .. code-block:: python

       # Filter out frames with < 4 pedestrians (old behavior)
       result = compute_individual_voronoi_polygons(traj_data, walkable_area)
       peds_per_frame = traj_data.data.groupby('frame').size()
       result = result[result['frame'].isin(peds_per_frame[peds_per_frame >= 4].index)]

- Improve profile computation memory efficiency
- Unification of plot function options: All plotting functions now accept a unified set of keyword arguments, improving consistency and ease of use across different plot types.

**Fixes:**

- Correctly plot Voronoi cells
- Return Pandas DataFrame in all analysis functions as specified in the documentation
- Minor plotting issues

Version 1.4.0 (2025-09-08)
==========================

**New features:**

- Add new trajectory loaders for the following simulation tools:
    * `Vadere <https://www.vadere.org/>`__
    * `crowd:it <https://www.accu-rate.de/software/crowdit/>`__
    * `Pathfinder <https://www.pathfinder.com/>`__
- Compute profiles in specified measurement area
- Compute neighbor distance
- Introduce *PedPy* errors

**What's changed:**

- Improved color handling in :code:`plot_neighborhood` function
- Modernized GitHub ReadMe

**Fixes:**

- Fixed geometry creation issues when obstacles touch boundary edges
- Resolved time-distance plotting bug to properly include all initial trajectory points

Version 1.3.0 (2025-02-02)
==========================

**New feature:**

*Continuity equation and fundamental diagram of pedestrians* [#f1]_ describes a new approach to compute the fundamental diagram for pedestrian dynamics.
This approach uses Voronoi decomposition to allow defintiions of density, speed and flow on the basis of trajectories in accordance with the continuity equation.
It also enables measurement along a line, handling different motion directions without losing velocity sign.

How to use the new method is shown in the following Jupyter-Notebook: :doc:`Fundamental Diagrams at Measurement Line <notebooks/fundamental_diagram_at_measurement_line>`

.. figure:: images/fd_continuity.png
    :width: 90%
    :align: center

    Left: Voronoi decomposition, Voronoi cells which intersect with the measurement line are indicated by color.
    Right: Voronoi decomposition, Red and blue indicate the main movememnt direction.

.. [#f1] J. Adrian, A. K. Boomers, S. Paetzke, and A. Seyfried, “Continuity equation and fundamental diagram of pedestrians.” arXiv, 2024. doi: 10.48550/ARXIV.2409.11857. Available: https://arxiv.org/abs/2409.11857

Version 1.2.0 (2024-09-27)
==========================

**New features:**

- New speed profile method: Gauss
- New spatial analysis method: Pair distribution function
- New core measurement method: Acceleration
- Improve plotting:
    * In distance-line plots, the line can be colored in the speed of the pedestrian

**What's changed:**

- Improve plotting
- Column identifiers are now exposed at top-level, e.g., can be imported with :code:`from pedpy import *`

**Fixes:**

- Fix bug in :code:`compute_crossing_frames`, returning the frame a pedestrian may stand on line
- Improve documentation:
    * Fix in developer guide
    * Fix data types not displayed correctly in some parts of documentation
    * Restructure methods page and add new category names
    * Add details about the Well-Known-Text (WKT) format
    * General minor documentation fixes and improvements

Version 1.1.3 (2024-08-30)
==========================

**Fixes:**

- Distance to time plot, now show the correct time

Version 1.1.2 (2024-06-16)
==========================

**Fixes:**

- Improve documentation: Show BibTeX for citation from Zenodo metadata (also for stable)

Version 1.1.1 (2024-06-12)
==========================

**Fixes:**

- Improve plotting of polygons:
    * Fill color of polygons does not show outside of the borders when using narraw :code:`line_width`
    * No gaps at the last point of the polygon boundary
- Improve documentation: Show BibTeX for citation from Zenodo metadata


Version 1.1.0 (2024-03-13)
==========================

**New features:**

* Add loading functions for different datatypes:
    * `JuPedSim <https://jupedsim.org/>`__ trajectory file
    * `Viswalk <https://www.ptvgroup.com/en-us/products/pedestrian-simulation-software-ptv-viswalk>`__ trajectory file
    * `Pedestrian Dynamics Data Archive <https://ped.fz-juelich.de/da/doku.php>`__ HDF5 file

* Improve profile computations:
    * Introduce separate function to compute speed and density profiles
    * Add classic and Gaussian density profile computation
    * Add mean speed profile computation

* Improve trajectory data:
    * Make trajectory data sliceable by frames: :code:`trajectory[0:100]`
    * Expose metadata as bounds, number pedestrians and frame range

**What's changed:**

* Nightly builds will no longer be uploaded to test-PyPI
* kwagrs now passed from plotting functions to matplotlib backend
* Support :class:`~shapely.GeometryCollection` as base for geometries
* Add support for Python 3.12
* Functions are now exposed at top-level, e.g., can be imported with :code:`from pedpy import *`

**Fixes:**

* Correct automatic computation of vmin and vmax when plotting profiles
* Use correct escape depending in plot label
* Improve documentation

Version 1.0.2 (2023-10-12)
==========================

**What's changed:**

* Make color map in plot_voronoi_cells adjustable

**Fixes:**

* Fix future warnings from Pandas
* Fix bug, when plotting multiple density distributions in subplots

Version 1.0.1 (2023-10-04)
==========================

**Fixes:**

- Add correct doi badge to documentation and readme

Version 1.0.0 (2023-09-22)
==========================

First release of *PedPy*.
