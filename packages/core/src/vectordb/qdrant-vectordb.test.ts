import { toQdrantFilter, toPointId, bm25Document } from './qdrant-vectordb';

describe('Qdrant adapter helpers', () => {
    it('translates the filter expressions claude-context emits', () => {
        expect(toQdrantFilter('')).toBeUndefined();
        expect(toQdrantFilter('relativePath == "src/a \\"b\\".ts"')).toEqual({ must: [{ key: 'relativePath', match: { value: 'src/a "b".ts' } }] });
        expect(toQdrantFilter("fileExtension in ['.ts', '.java']")).toEqual({ must: [{ key: 'fileExtension', match: { any: ['.ts', '.java'] } }] });
        expect(() => toQdrantFilter('startLine > 3')).toThrow(/Unsupported/);
    });

    it('maps string ids to stable UUIDs', () => {
        expect(toPointId('chunk_abc')).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/);
        expect(toPointId('chunk_abc')).toBe(toPointId('chunk_abc'));
        expect(toPointId('chunk_abc')).not.toBe(toPointId('chunk_abd'));
    });

    it('asks Qdrant to compute BM25 server-side', () => {
        expect(bm25Document('loan schedule')).toEqual({ text: 'loan schedule', model: 'qdrant/bm25' });
        expect(bm25Document('x', 120)).toEqual({ text: 'x', model: 'qdrant/bm25', options: { avg_len: 120 } });
    });
});
