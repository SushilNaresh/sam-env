# File: logic/topology.py
# Version: 1.0.0
# Last Updated: 2025-12-31
# Description: Topological analysis engine to link structural elements (Walls) 
# to spatial elements (Rooms). Creates the "Real Home" logic hierarchy.

import cv2
import numpy as np
import math

class TopologyAnalyzer:
    def __init__(self, walls, rooms, doors, windows):
        self.walls = walls # List of (x1, y1, x2, y2, thickness)
        self.rooms = rooms # List of contours
        self.doors = doors
        self.windows = windows
        self.room_relationships = {} 

    def analyze(self):
        """
        Main logic entry point. 
        Associates walls, doors, and windows with specific rooms.
        """
        for i in range(len(self.rooms)):
            self.room_relationships[i] = {
                'walls': [],
                'windows': [],
                'doors': [],
                'furniture': [],
                'neighbors': set() 
            }

        # 1. Map Walls to Rooms
        for w_idx, wall in enumerate(self.walls):
            x1, y1, x2, y2, _ = wall
            wall_center = ((x1+x2)/2, (y1+y2)/2)
            
            matched_rooms = []
            for r_idx, room_cnt in enumerate(self.rooms):
                dist = cv2.pointPolygonTest(room_cnt, wall_center, True)
                if abs(dist) < 30: 
                    self.room_relationships[r_idx]['walls'].append(w_idx)
                    matched_rooms.append(r_idx)
            
            if len(matched_rooms) >= 2:
                for i in range(len(matched_rooms)):
                    for j in range(i + 1, len(matched_rooms)):
                        r1 = matched_rooms[i]
                        r2 = matched_rooms[j]
                        self.room_relationships[r1]['neighbors'].add(r2)
                        self.room_relationships[r2]['neighbors'].add(r1)

        # 2. Map Windows/Doors
        for d_idx, door in enumerate(self.doors):
            self._assign_opening_to_room(door, d_idx, 'doors')
            
        for win_idx, window in enumerate(self.windows):
            self._assign_opening_to_room(window, win_idx, 'windows')

        return self.room_relationships

    def _assign_opening_to_room(self, contour, obj_idx, type_key):
        M = cv2.moments(contour)
        if M["m00"] == 0: return
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        center = (cx, cy)

        best_room = -1
        min_dist = float('inf')

        for r_idx, room_cnt in enumerate(self.rooms):
            dist = cv2.pointPolygonTest(room_cnt, center, True)
            if dist >= 0:
                best_room = r_idx
                break
            if abs(dist) < min_dist:
                min_dist = abs(dist)
                best_room = r_idx
        
        if best_room != -1 and min_dist < 50:
            self.room_relationships[best_room][type_key].append(obj_idx)

    def print_report(self):
        print("\n=== TOPOLOGICAL ANALYSIS REPORT ===")
        for r_idx, data in self.room_relationships.items():
            print(f"Room {r_idx + 1}:")
            print(f"  - Walls Count:   {len(data['walls'])}")
            print(f"  - Windows Count: {len(data['windows'])}")
            print(f"  - Doors Count:   {len(data['doors'])}")
            print(f"  - Neighbors:     Room {list(np.array(list(data['neighbors'])) + 1)}")
        print("===================================\n")
