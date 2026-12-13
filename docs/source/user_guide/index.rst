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

Showcases
=========

The following notebooks demonstrate complete end-to-end analyses with *PedPy*:

.. list-table::
    :widths: 20 80

    * - :doc:`Fundamental Diagram <../notebooks/fundamental_diagram>`
      - Compute the fundamental diagram of an experiment with the four different measurement methods offered by *PedPy*.
    * - :doc:`Fundamental Diagrams at Measurement Line <../notebooks/fundamental_diagram_at_measurement_line>`
      - Calculate pedestrian flow characteristics using trajectory data, following the methodology in
        `Continuity equation and fundamental diagram of pedestrians <https://arxiv.org/pdf/2409.11857>`_.
        This approach ensures consistency with the continuity equation when analyzing movement patterns
        along measurement lines.

.. toctree::
   :maxdepth: 2
   :hidden:

   Measurement Setup <../notebooks/measurement_setup>
   Load Trajectories <../notebooks/load_trajectories>
   Preprocessing <../notebooks/preprocessing>
   Analysis <../notebooks/analysis>
   Working with Results <../notebooks/working_with_results>
   Fundamental Diagram <../notebooks/fundamental_diagram>
   Fundamental Diagrams at Measurement Line <../notebooks/fundamental_diagram_at_measurement_line>
