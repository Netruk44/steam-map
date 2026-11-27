"""Pinned tokenizer/input contract shared without loading encoder weights."""
import json
import sys


PAGE_BANKS = {
    'reviews': ('pages', 'vectors', 'profiles', 'profile_inputs', ''),
    'store': ('store_pages', 'store_page_vectors', 'store_profiles', 'store_profile_inputs', 'store_page_'),
}


def page_recipe(db, recipe, source):
    from shared.pipeline.common import meta
    from shared.store_embeddings import TEMPLATE

    template = (review_template(db, recipe) if source == 'reviews'
                else meta(db, 'store_page_template', TEMPLATE))
    return {**recipe, 'template_text': template}



def review_template(db, recipe):
    """Use the paging selection, or the existing recipe on older datasets."""
    from shared.pipeline.common import meta

    recorded = meta(db, 'review_page_template')
    if recorded is not None:
        return recorded
    embedding = meta(db, 'embedding_config')
    return embedding['recipe']['template_text'] if embedding else recipe['template_text']


def tokenizer_model(run):
    sys.path.insert(0, str(run / 'assets/vendor'))
    from qwen3_model import Qwen3Model
    recipe = json.loads((run / 'assets/config/embedding.json').read_text())
    expected = recipe['model']
    m = Qwen3Model(model_name=expected['model_name'], revision=expected['resolved_revision'],
                  max_length=expected['max_length'], local_files_only=True, load_weights=False)
    actual = m.get_provenance()
    for key in ['model_name', 'resolved_revision', 'model_config_sha256', 'tokenizer_sha256', 'max_length', 'pooling',
                'document_instruction', 'document_special_tokens', 'implementation_sha256']:
        if actual[key] != expected[key]:
            raise ValueError('Embedding recipe differs from tested control: ' + key)
    return m, recipe

