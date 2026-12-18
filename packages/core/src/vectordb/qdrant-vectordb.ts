import { createHash } from 'crypto';
import { QdrantClient } from '@qdrant/js-client-rest';
import {
    VectorDocument,
    SearchOptions,
    VectorSearchResult,
    VectorDatabase,
    HybridSearchRequest,
    HybridSearchOptions,
    HybridSearchResult,
} from './types';

export interface QdrantConfig {
    url?: string;      // default http://localhost:6333
    apiKey?: string;
    bm25AvgLen?: number;
}

const DENSE = 'vector';
const SPARSE = 'sparse_vector';
// Qdrant collections have no description field, so descriptions live in this small side collection.
const META_COLLECTION = 'claude_context_meta';

/** Qdrant point ids must be uint or UUID; map claude-context's string ids to a stable UUID. */
export function toPointId(id: string): string {
    const h = createHash('sha1').update(id).digest('hex');
    return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20, 32)}`;
}

/**
 * Full BM25 (k1 = 1.2, b = 0.75) computed by Qdrant itself: the collection's sparse vector uses
 * modifier 'idf' and the server-side 'qdrant/bm25' model turns raw text into term-frequency weights.
 * avg_len is the corpus' average chunk length in tokens (QDRANT_BM25_AVG_LEN, Qdrant default 256).
 */
export function bm25Document(text: string, avgLen?: number): Record<string, any> {
    return { text, model: 'qdrant/bm25', ...(avgLen && { options: { avg_len: avgLen } }) };
}

/**
 * Translate the Milvus filter expressions claude-context emits into Qdrant filters.
 * Supported: `field == "value"`, `field in ['a', 'b']`, and empty (no filter).
 */
export function toQdrantFilter(expr?: string): Record<string, any> | undefined {
    if (!expr || !expr.trim()) return undefined;
    const eq = expr.match(/^\s*(\w+)\s*==\s*"((?:[^"\\]|\\.)*)"\s*$/);
    if (eq) return { must: [{ key: eq[1], match: { value: eq[2].replace(/\\(.)/g, '$1') } }] };
    const inList = expr.match(/^\s*(\w+)\s+in\s+\[(.*)\]\s*$/);
    if (inList) {
        const values = [...inList[2].matchAll(/'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)"/g)].map(m => m[1] ?? m[2]);
        return { must: [{ key: inList[1], match: { any: values } }] };
    }
    throw new Error(`[QdrantDB] Unsupported filter expression: ${expr}`);
}

export class QdrantVectorDatabase implements VectorDatabase {
    private client: QdrantClient;
    private bm25AvgLen?: number;

    constructor(config: QdrantConfig = {}) {
        this.client = new QdrantClient({ url: config.url || 'http://localhost:6333', apiKey: config.apiKey, checkCompatibility: false });
        this.bm25AvgLen = config.bm25AvgLen;
    }

    private async create(collectionName: string, dimension: number, description: string | undefined, hybrid: boolean) {
        await this.client.createCollection(collectionName, {
            vectors: { [DENSE]: { size: dimension, distance: 'Cosine' } },
            ...(hybrid && { sparse_vectors: { [SPARSE]: { modifier: 'idf' } } }),
        });
        for (const field of ['relativePath', 'fileExtension']) {
            await this.client.createPayloadIndex(collectionName, { field_name: field, field_schema: 'keyword', wait: true });
        }
        await this.setDescription(collectionName, description || '');
    }

    private async setDescription(collectionName: string, description: string) {
        if (!(await this.client.collectionExists(META_COLLECTION)).exists) {
            await this.client.createCollection(META_COLLECTION, { vectors: { size: 1, distance: 'Dot' } });
        }
        await this.client.upsert(META_COLLECTION, {
            wait: true,
            points: [{ id: toPointId(collectionName), vector: [0], payload: { collection: collectionName, description } }],
        });
    }

    createCollection(collectionName: string, dimension: number, description?: string) {
        return this.create(collectionName, dimension, description, false);
    }

    createHybridCollection(collectionName: string, dimension: number, description?: string) {
        return this.create(collectionName, dimension, description, true);
    }

    async dropCollection(collectionName: string): Promise<void> {
        await this.client.deleteCollection(collectionName);
        if ((await this.client.collectionExists(META_COLLECTION)).exists) {
            await this.client.delete(META_COLLECTION, { wait: true, points: [toPointId(collectionName)] });
        }
    }

    async hasCollection(collectionName: string): Promise<boolean> {
        return (await this.client.collectionExists(collectionName)).exists;
    }

    async listCollections(): Promise<string[]> {
        const { collections } = await this.client.getCollections();
        return collections.map(c => c.name).filter(n => n !== META_COLLECTION);
    }

    private payload(doc: VectorDocument) {
        return {
            id: doc.id,
            content: doc.content,
            relativePath: doc.relativePath,
            startLine: doc.startLine,
            endLine: doc.endLine,
            fileExtension: doc.fileExtension,
            metadata: doc.metadata,
        };
    }

    async insert(collectionName: string, documents: VectorDocument[]): Promise<void> {
        if (!documents.length) return;
        await this.client.upsert(collectionName, {
            wait: true,
            points: documents.map(d => ({ id: toPointId(d.id), vector: { [DENSE]: d.vector }, payload: this.payload(d) })),
        });
    }

    async insertHybrid(collectionName: string, documents: VectorDocument[]): Promise<void> {
        if (!documents.length) return;
        await this.client.upsert(collectionName, {
            wait: true,
            points: documents.map(d => ({
                id: toPointId(d.id),
                vector: { [DENSE]: d.vector, [SPARSE]: bm25Document(d.content, this.bm25AvgLen) } as any,
                payload: this.payload(d),
            })),
        });
    }

    private toDocument(payload: Record<string, any> | null | undefined): VectorDocument {
        const p = payload || {};
        return {
            id: p.id,
            vector: [],
            content: p.content,
            relativePath: p.relativePath,
            startLine: p.startLine,
            endLine: p.endLine,
            fileExtension: p.fileExtension,
            metadata: p.metadata || {},
        };
    }

    async search(collectionName: string, queryVector: number[], options?: SearchOptions): Promise<VectorSearchResult[]> {
        const res = await this.client.query(collectionName, {
            query: queryVector,
            using: DENSE,
            limit: options?.topK || 10,
            filter: toQdrantFilter(options?.filterExpr),
            score_threshold: options?.threshold,
            with_payload: true,
        });
        return res.points.map(p => ({ document: this.toDocument(p.payload), score: p.score }));
    }

    async hybridSearch(collectionName: string, searchRequests: HybridSearchRequest[], options?: HybridSearchOptions): Promise<HybridSearchResult[]> {
        const filter = toQdrantFilter(options?.filterExpr);
        const prefetch = searchRequests.map(r =>
            typeof r.data === 'string'
                ? { query: bm25Document(r.data, this.bm25AvgLen) as any, using: SPARSE, limit: r.limit, filter }
                : { query: r.data, using: DENSE, limit: r.limit, filter });
        // ponytail: always RRF; claude-context only requests 'rrf'. Map 'weighted' to Qdrant formula queries if it ever does.
        const res = await this.client.query(collectionName, {
            prefetch,
            query: { fusion: 'rrf' },
            limit: options?.limit || 10,
            filter,
            with_payload: true,
        });
        return res.points.map(p => ({ document: this.toDocument(p.payload), score: p.score }));
    }

    async delete(collectionName: string, ids: string[]): Promise<void> {
        if (!ids.length) return;
        await this.client.delete(collectionName, { wait: true, points: ids.map(toPointId) });
    }

    async query(collectionName: string, filter: string, outputFields: string[], limit?: number): Promise<Record<string, any>[]> {
        const rows: Record<string, any>[] = [];
        let offset: any = undefined;
        do {
            const page = await this.client.scroll(collectionName, {
                filter: toQdrantFilter(filter),
                limit: Math.min(limit ? limit - rows.length : 1000, 1000),
                offset,
                with_payload: outputFields.length ? outputFields : true,
                with_vector: false,
            });
            rows.push(...page.points.map(p => ({ ...(p.payload || {}) })));
            offset = page.next_page_offset;
        } while (offset !== null && offset !== undefined && (!limit || rows.length < limit));
        return rows;
    }

    async getCollectionDescription(collectionName: string): Promise<string> {
        if (!(await this.client.collectionExists(META_COLLECTION)).exists) return '';
        const [point] = await this.client.retrieve(META_COLLECTION, { ids: [toPointId(collectionName)], with_payload: true });
        return (point?.payload?.description as string) || '';
    }

    async checkCollectionLimit(): Promise<boolean> {
        return true; // self-hosted Qdrant has no collection quota
    }

    async getCollectionRowCount(collectionName: string): Promise<number> {
        try {
            return (await this.client.count(collectionName, { exact: true })).count;
        } catch {
            return -1;
        }
    }
}
