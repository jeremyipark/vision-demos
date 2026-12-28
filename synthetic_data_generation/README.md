# Synthetic Data Generation

As part of my PhD at NC State, I worked on sim-to-real pipelines for computer vision in agriculture
([dissertation](https://repository.lib.ncsu.edu/items/9bc24fe7-6e72-48b3-a588-4a736a4b5a7d)). I think synthetic data is a great way to
augment computer vision systems.

| Project | What it does |
|---|---|
| **[kitchen_robot](kitchen_robot/)** | Renders a white home robot on wheels folding laundry in a Blender kitchen, with simulated cloth and SAM 3.1 labels. [action_labeling](kitchen_robot/action_labeling/) names each action in the video with Qwen 4. |
| **[street_scene](street_scene/)** | Renders a street in Blender in four weather conditions and measures how far traffic moves each frame's embedding from the empty street. |
| **[backyard_scene](backyard_scene/)** | Renders a deer visiting a North Carolina backyard in Blender and shows each frame's embedding move away from the empty yard and back. |

### Robotics

<table>
  <tr>
    <td align="center"><img src="kitchen_robot/readme_images/auto_labeled.jpg" width="400" alt="The robot folding a towel, seen from its own eyes, with SAM 3.1 labels on the arms, towel and tableware"><br>Kitchen robot, labeled with SAM 3.1</td>
    <td align="center"><a href="kitchen_robot/action_labeling/"><img src="kitchen_robot/action_labeling/readme_images/thumbnail.jpg" width="400" alt="The robot folding a towel with masks on the arms, towels and tableware, and an Action Timeline below"></a><br>Actions labeled with Qwen 4</td>
  </tr>
</table>

### Street scene

<table>
  <tr>
    <td align="center"><img src="street_scene/readme_images/day.jpg" width="400" alt="Clear day street scene"><br>Clear day</td>
    <td align="center"><img src="street_scene/readme_images/dusk.jpg" width="400" alt="Rainy dusk street scene"><br>Rainy dusk</td>
  </tr>
  <tr>
    <td align="center"><img src="street_scene/readme_images/night.jpg" width="400" alt="Night street scene"><br>Night</td>
    <td align="center"><img src="street_scene/readme_images/snow.jpg" width="400" alt="Snow street scene"><br>Snow</td>
  </tr>
</table>

### Backyard scene

<table>
  <tr>
    <td align="center"><img src="backyard_scene/readme_images/no_deer.jpg" width="400" alt="Backyard with no deer"></td>
    <td align="center"><img src="backyard_scene/readme_images/deer.jpg" width="400" alt="Deer grazing in the backyard"></td>
  </tr>
</table>
