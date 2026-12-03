"""Persist project envelopes without compiling or validating unfinished models."""
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from project_store import get_project_store, ProjectConflict

router = APIRouter()


class ProjectPayload(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True)
    id: str = Field(min_length=1,max_length=128,pattern=r'^[A-Za-z0-9][A-Za-z0-9_-]*$')
    name: str = Field(min_length=1,max_length=200)
    type: Literal['pretrain','sft','rlhf']
    createdAt: str = Field(min_length=1,max_length=64)
    updatedAt: str = Field(min_length=1,max_length=64)
    modelConfig: dict[str,Any]
    trainingConfig: dict[str,Any]
    currentStep: int = Field(ge=0,le=3)
    lastRunId: str | None = Field(None,min_length=1,max_length=128)

    @field_validator('name')
    @classmethod
    def nonempty_name(cls, value):
        if not value.strip():
            raise ValueError('Project name must be nonempty.')
        return value.strip()

    @field_validator('createdAt','updatedAt')
    @classmethod
    def timestamp(cls, value):
        datetime.fromisoformat(value.replace('Z','+00:00'))
        return value

class ProjectChanges(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True)
    name: str | None = Field(None,min_length=1,max_length=200)
    type: Literal['pretrain','sft','rlhf'] | None = None
    modelConfig: dict[str,Any] | None = None
    trainingConfig: dict[str,Any] | None = None
    currentStep: int | None = Field(None,ge=0,le=3)
    lastRunId: str | None = Field(None,min_length=1,max_length=128)

    @model_validator(mode='after')
    def valid_changes(self):
        changes = self.model_dump(exclude_unset=True)
        if not changes:
            raise ValueError('Provide at least one project change.')
        if any(value is None and key != 'lastRunId' for key,value in changes.items()):
            raise ValueError('Only lastRunId can be cleared with null.')
        if 'name' in changes:
            self.name = ProjectPayload.nonempty_name(changes['name'])
        return self


class UpdateProject(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True)
    changes: ProjectChanges
    expected_revision: int = Field(ge=1)


class MigrateProjects(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True)
    projects: list[ProjectPayload]

    @model_validator(mode='after')
    def unique_projects(self):
        ids = [project.id for project in self.projects]
        if len(ids) != len(set(ids)):
            raise ValueError('Migration project IDs must be unique.')
        return self


def perform(method, *args):
    try:
        return method(*args)
    except ProjectConflict as error:
        raise HTTPException(409,detail=dict(message=str(error),current=error.current,deleted=error.deleted))
    except KeyError:
        raise HTTPException(404,'Project not found')
    except (ValueError,TypeError) as error:
        raise HTTPException(422,str(error))


@router.get('')
def list_projects():
    return {'projects':get_project_store().list()}


@router.post('')
def create_project(project: ProjectPayload):
    return perform(get_project_store().create,project.model_dump(exclude_none=True))


@router.post('/migrate')
def migrate_projects(request: MigrateProjects):
    return perform(get_project_store().migrate,[project.model_dump(exclude_none=True) for project in request.projects])


@router.patch('/{project_id}')
def update_project(project_id: str, request: UpdateProject):
    return perform(get_project_store().update,project_id,request.changes.model_dump(exclude_unset=True),request.expected_revision)


@router.delete('/{project_id}')
def delete_project(project_id: str, expected_revision: int = Query(ge=1)):
    return perform(get_project_store().delete,project_id,expected_revision)
