===========
User Guide
===========

.. list-table::
    :widths: 20 80

    * - :doc:`Measurement Setup <../notebooks/measurement_setup>`
      - Define the walkable area with its obstacles, and the measurement areas and lines used in the analysis.
    * - :doc:`Load Trajectories <../notebooks/load_trajectories>`
      - Import pedestrian movement data from the supported file formats (text, HDF5, Viswalk, Vadere, Pathfinder, Crowd:it, JuPedSim) or from a Pandas DataFrame, and validate it against the walkable area.
    * - :doc:`Preprocessing <../notebooks/preprocessing>`
      - Detect and correct outliers and invalid trajectories before the analysis.
    * - :doc:`Analysis <../notebooks/analysis>`
      - Compute density, speed, flow, acceleration, neighborhood, distance to entrance, profiles, RSET maps, and spatial analysis methods.
    * - :doc:`Working with Results <../notebooks/working_with_results>`
      - Handle the data and results with Pandas: filter the data, access specific columns, combine results, and save them to disk.

.. toctree::
   :maxdepth: 2
   :hidden:

   Measurement Setup <../notebooks/measurement_setup>
   Load Trajectories <../notebooks/load_trajectories>
   Preprocessing <../notebooks/preprocessing>
   Analysis <../notebooks/analysis>
   Working with Results <../notebooks/working_with_results>
