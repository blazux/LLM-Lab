import axios from 'axios'
import type { Project } from '../types'

const BASE = '/api/projects'
export type ProjectChanges = Partial<Pick<Project, 'name' | 'type' | 'modelConfig' | 'trainingConfig' | 'currentStep' | 'lastRunId'>>
export interface ProjectMigration { projects: Project[]; created_ids: string[]; existing_ids: string[]; deleted_ids: string[] }
function withoutRevision(project: Project) { const { revision: _revision, ...body } = project; return body }
export async function listProjects(): Promise<Project[]> { return (await axios.get(BASE)).data.projects }
export async function createProject(project: Project): Promise<Project> { return (await axios.post(BASE, withoutRevision(project))).data }
export async function patchProject(id: string, changes: ProjectChanges, revision: number): Promise<Project> { return (await axios.patch(`${BASE}/${encodeURIComponent(id)}`, { changes, expected_revision: revision })).data }
export async function deleteProject(id: string, revision: number): Promise<void> { await axios.delete(`${BASE}/${encodeURIComponent(id)}`, { params: { expected_revision: revision } }) }
export async function migrateProjects(projects: Project[]): Promise<ProjectMigration> { return (await axios.post(`${BASE}/migrate`, { projects: projects.map(withoutRevision) })).data }
