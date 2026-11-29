# WallE vision

The camera code for WallE, an FTC robot that follows a person: it finds everyone in the webcam
picture, follows the one you pick, tells people apart (by face, then by body), and works out how
far away they are.

| Folder | What's in it |
|---|---|
| `robot/teamcode` | The robot code (FTC SDK 11.1). `PersonTracker.java` is the vision code; `FollowObject.java` is the Follow Person OpMode that drives by it; `WallEDrive.java` is the motors it needs; `readme.md` explains how it all works. |
| `robot/assets` | The models the vision code runs (NanoDet-Plus, MediaPipe Pose, OSNet-AIN, YuNet, SFace) and their licences. |
| `saved-object-tracking` | Following objects (switched off for now) and its model, VitTrack. |
| `tools` | Quick checks run on a Mac without the robot: following a person, vision on recorded footage, exits, empty rooms, labelling (Market-1501) and faces (LFW). They run from the WallE Simulator's folder. |

The code lives in the robot's Android Studio project; `sync.sh` copies it here and uploads it.
