# File: bim/ifc_builder.py
# Version: 1.1.1
# Last Updated: 2025-12-31
# Description: IFC Generation module. Handles creation of Project, Site, Building, Storey,
# and all elements (Wall, Space, Furnishing, Door, Window). Includes robust manual fallback for context setup.

import ifcopenshell
import ifcopenshell.api
import time
import uuid
import os
import cv2

class IFCBuilder:
    def __init__(self, output_dir=None):
        self.output_dir = output_dir
        self.model = ifcopenshell.file()
        self.project = self.model.create_entity("IfcProject", GlobalId=ifcopenshell.guid.new(), Name="Project")
        self.scale_factor = 0.01

        self._log("Initializing IFC Builder...")

        context_initialized = False
        try:
            # Try the standard API first
            ifcopenshell.api.run("project.initialize_context", self.model)
            context_initialized = True
        except (ImportError, ModuleNotFoundError, AttributeError):
            # API module missing is common in some builds; use manual setup silently
            self._log("Info: Using manual context setup (Standard API modules not found).")
        except Exception as e:
            self._log(f"Info: API initialization failed ({e}). Switching to manual context setup.")
        
        if not context_initialized:
            self._manual_context_setup()
        
        try:
            self.site = ifcopenshell.api.run("root.create_entity", self.model, ifc_class="IfcSite", name="My Site")
            self.building = ifcopenshell.api.run("root.create_entity", self.model, ifc_class="IfcBuilding", name="Building A")
            self.storey = ifcopenshell.api.run("root.create_entity", self.model, ifc_class="IfcBuildingStorey", name="Ground Floor")

            self.container_rel = self.model.create_entity(
                "IfcRelContainedInSpatialStructure",
                GlobalId=ifcopenshell.guid.new(),
                Name="BuildingStoreyContainer",
                RelatingStructure=self.storey,
                RelatedElements=[]
            )

            ifcopenshell.api.run("aggregate.assign_object", self.model, relating_object=self.project, products=[self.site])
            ifcopenshell.api.run("aggregate.assign_object", self.model, relating_object=self.site, products=[self.building])
            ifcopenshell.api.run("aggregate.assign_object", self.model, relating_object=self.building, products=[self.storey])
        except Exception as e:
            self._log(f"Error initializing IFC hierarchy: {e}")

    def _log(self, message):
        print(message)
        if self.output_dir:
            try:
                log_file = os.path.join(self.output_dir, "ifc_builder.log")
                with open(log_file, "a") as f:
                    f.write(f"[{time.strftime('%H:%M:%S')}] {message}\n")
            except: pass

    def _manual_context_setup(self):
        try:
            self._log("Performing manual context setup...")
            units = [
                self.model.createIfcSIUnit(None, "LENGTHUNIT", None, "METRE"),
                self.model.createIfcSIUnit(None, "AREAUNIT", None, "SQUARE_METRE")
            ]
            self.project.UnitsInContext = self.model.createIfcUnitAssignment(units)
            origin = self.model.createIfcCartesianPoint((0.0, 0.0, 0.0))
            wcs = self.model.createIfcAxis2Placement3D(origin, 
                self.model.createIfcDirection((0.0, 0.0, 1.0)), 
                self.model.createIfcDirection((1.0, 0.0, 0.0)))
            self.context = self.model.createIfcGeometricRepresentationContext("Model", "Model", 3, 1e-05, wcs, None)
            self.project.RepresentationContexts = [self.context]
        except Exception as e:
             self._log(f"Error in manual context setup: {e}")

    def create_project(self, name):
        self.project.Name = name

    def _add_to_storey(self, element):
        try:
            current_elements = list(self.container_rel.RelatedElements)
            current_elements.append(element)
            self.container_rel.RelatedElements = current_elements
        except Exception as e:
            self._log(f"Error adding element to storey: {e}")

    def add_wall(self, x1, y1, x2, y2, thickness=0.2):
        wall = ifcopenshell.api.run("root.create_entity", self.model, ifc_class="IfcWall", name="Wall")
        self._add_to_storey(wall)
        
    def add_space(self, contour, name="Room", elevation=0):
        space = ifcopenshell.api.run("root.create_entity", self.model, ifc_class="IfcSpace", name=name)
        self._add_to_storey(space)

    def add_furniture(self, contour, name="Furniture"):
        furn = ifcopenshell.api.run("root.create_entity", self.model, ifc_class="IfcFurnishingElement", name=name)
        self._add_to_storey(furn)

    def add_door(self, x, y, name="Door"):
        door = ifcopenshell.api.run("root.create_entity", self.model, ifc_class="IfcDoor", name=name)
        self._add_to_storey(door)

    def add_window(self, x, y, name="Window"):
        window = ifcopenshell.api.run("root.create_entity", self.model, ifc_class="IfcWindow", name=name)
        self._add_to_storey(window)

    def save(self, filepath):
        self._log(f"Saving IFC model to {filepath}")
        self.model.write(filepath)
