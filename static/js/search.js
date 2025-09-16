// 搜索功能增强脚本

// 等待DOM加载完成
document.addEventListener('DOMContentLoaded', function() {
    // 搜索结果高亮
    function highlightSearchResults() {
        const urlParams = new URLSearchParams(window.location.search);
        const query = urlParams.get('q');
        
        if (query) {
            const searchResults = document.querySelectorAll('.search-result');
            searchResults.forEach(result => {
                const content = result.innerHTML;
                const highlightedContent = content.replace(
                    new RegExp(query, 'gi'),
                    `<mark>$&</mark>`
                );
                result.innerHTML = highlightedContent;
            });
        }
    }
    
    // 搜索建议功能
    function setupSearchSuggestions() {
        const searchInput = document.querySelector('#search-input');
        if (!searchInput) return;
        
        const suggestions = [
            '算法', '机器学习', '深度学习', '计算机视觉',
            '自然语言处理', 'Python', 'JavaScript', 'React',
            '项目', '笔记', '学习', '技能'
        ];
        
        searchInput.addEventListener('input', function() {
            const value = this.value.toLowerCase();
            if (value.length < 2) return;
            
            const matchedSuggestions = suggestions.filter(suggestion => 
                suggestion.toLowerCase().includes(value)
            );
            
            // 显示建议（这里可以扩展UI）
            console.log('搜索建议:', matchedSuggestions);
        });
    }
    
    // 初始化功能
    highlightSearchResults();
    setupSearchSuggestions();
});

// 平滑滚动到锚点
function smoothScrollToAnchor() {
    const links = document.querySelectorAll('a[href^="#"]');
    links.forEach(link => {
        link.addEventListener('click', function(e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
}

// 页面加载完成后执行
window.addEventListener('load', smoothScrollToAnchor);