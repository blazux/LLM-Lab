import axios from 'axios'

export interface HuggingFaceConnection {
  connected: boolean
  source: 'profile' | 'environment' | 'cache' | null
  verified: boolean
  username?: string
  display_name?: string
}
const endpoint = '/api/profile/huggingface'
export async function getHuggingFaceConnection(): Promise<HuggingFaceConnection> { return (await axios.get(endpoint)).data }
export async function connectHuggingFace(token: string): Promise<HuggingFaceConnection> { return (await axios.post(endpoint, { token })).data }
export async function checkHuggingFaceConnection(): Promise<HuggingFaceConnection> { return (await axios.post(`${endpoint}/check`, {})).data }
export async function disconnectHuggingFace(): Promise<HuggingFaceConnection> { return (await axios.delete(endpoint)).data }
