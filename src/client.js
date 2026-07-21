const getPrediction = async (data) => {
    try {
        const url = process.env.API_URL || 'http://localhost:8080/predict';
        const response = await fetch(url, {
            method: 'POST',
            body: JSON.stringify(data)
        });
        if (!response.ok) {
            console.error(`HTTP error! status: ${response.status}`);
            throw new Error('An error occurred during prediction');
        }
        return await response.json();
    } catch (error) {
        if (error.message === 'An error occurred during prediction') {
            throw error;
        }
        console.error('Fetch error:', error);
        throw new Error('An error occurred during prediction');
    }
};
